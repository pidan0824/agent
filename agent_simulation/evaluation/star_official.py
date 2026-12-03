"""Backend adapter for ezelikman/STaR's actual eval_examples loop.

The vendored loop owns blind generation and failed-answer rationalization.
Only inference, task answer parsing, and chat-format export are local adapters.
This module does not implement the paper's outer fine-tuning loop.
"""

from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import random
from types import SimpleNamespace

from agent_simulation.agents.schemas import strict_json
from agent_simulation.data.common import require
from agent_simulation.evaluation.star_requests import request_for, parse_answer, validate_case
from agent_simulation.agents.actions import actions_equal, purchase_compatible_response
from agent_simulation.data.common import canonical_digest as digest
from agent_simulation.evaluation.customer_request_metrics import response_diagnostics, response_metrics

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "third_party" / "STaR" / "device_inference.py"
PROVENANCE = json.loads((ROOT / "third_party" / "star-source.json").read_text())
ENGINE = "ezelikman-star"
COMMIT = PROVENANCE["commit"]
TEMPERATURE = 0.01
TOP_P = 0.9
RECORD_PROTOCOL = "official-star-record-v2"


def initial_plan(cases, *, seed):
    return [dict(case_id=c["case_id"], generation_mode="blind", sample_index=0,
                 temperature=TEMPERATURE, seed=seed, engine=ENGINE,
                 upstream_commit=COMMIT) for c in cases]


def check_answer(case, record):
    """Task adapter: parse the JSON answer, then compare with the observed action.

No prose scoring, citation-count gate, seller-change gate or semantic judge.
The task's existing JSON schema still defines a well-formed response.
"""
    value, error = parse_answer(case, record)
    if error:
        return dict(accepted=False, valid_format=False, exact_action=False, reasons=[error])
    exact = actions_equal(value['action'], case['target'])
    policy = case.get('action_match_policy', 'exact')
    require(policy in ('exact', 'purchase_compatible'), 'Unknown action match policy')
    response = case['role'] == 'customer' and case.get('stage', 'response') == 'response'
    require(policy == 'exact' or response, 'Purchase compatibility is Response-only')
    compatible = purchase_compatible_response(value['action'], case['target']) if response else exact
    accepted = exact or policy == 'purchase_compatible' and compatible
    return dict(accepted=accepted, valid_format=True, exact_action=exact,
                purchase_compatible_action=compatible, action_match_policy=policy,
                reasons=[] if accepted else ['observed_action_mismatch'])


def run_round(cases, generate=None, *, records=(), append=None, seed=20261129, tokenizer=None, generation=None):
    """Run/replay the official loop. Cached calls make interrupted runs resumable.

Batch size one is intentional: upstream does not flush incomplete tail batches.
All fit cases participate, including unchanged Seller prices.
"""
    require(all(c["partition"] == "fit" and c["source_split"] == "train" for c in cases),
            "STaR generation uses fit training cases only")
    for case in cases:
        validate_case(case)
    by_id = {c["case_id"]: c for c in cases}
    require(len(by_id) == len(cases), "Duplicate case ID")
    provenance = deepcopy(generation) if generation is not None else dict(backend="injected", model=None, seed=seed)
    cache = {}
    for row in records:
        require(row.get("record_protocol") == RECORD_PROTOCOL,
                "Unsupported STaR records; regenerate with the current record format")
        key = (row["case_id"], row["generation_mode"])
        require(row.get("engine") == ENGINE and row.get("upstream_commit") == COMMIT,
                "Records are not from this official STaR integration")
        require(key[0] in by_id and key[1] in ("blind", "answer_conditioned")
                and row["sample_index"] == 0 and key not in cache, "Invalid or duplicate attempt")
        expected_task = digest([ENGINE, COMMIT, *key, request_for(by_id[key[0]], key[1]), row["generation"]])
        require(row["task_id"] == expected_task, "Record request/generator identity changed")
        if generation is not None:
            require(row["generation"] == provenance, "Generation settings changed")
        cache[key] = row

    spec = importlib.util.spec_from_file_location("ecommerce_star_upstream", SOURCE)
    upstream = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(upstream)
    # Each invocation gets an isolated module namespace; no global monkeypatch
    # of transformers/JAX or the application's inference client is involved.
    upstream.args = SimpleNamespace(eval_batch_size=1, rationalize=True, gen_length=0)
    upstream.params = {"p_rationalization": 1.0}
    upstream.random = random.Random(seed)
    upstream.seq = upstream.hint_seq = 0  # Token capacity is owned by AgenticClient.
    upstream.gen_params = {}
    upstream.target_save = None  # Chat JSONL is written by the callback below.
    upstream.split = "train"
    used, selected, decisions, ordered = set(), [], [], []
    response_attempts = {mode: [] for mode in ("blind", "answer_conditioned")}

    def eval_batch(examples, prompts, seq, tok, gen_length, gen_params, accuracy,
                   target_save, hint=False, direct=False):
        success = []
        mode = "answer_conditioned" if hint else "blind"
        for index, (category, case) in enumerate(examples):
            key = (case["case_id"], mode)
            if key not in cache:
                require(generate is not None, f"Missing {mode} attempt for {key[0]}")
                request = request_for(case, mode)
                task_id = digest([ENGINE, COMMIT, *key, request, provenance])
                try:
                    reply, error = generate(request, task_id)
                except Exception as exc:
                    exc.add_note(f"STaR generation: case={key[0]} mode={mode} task={task_id}")
                    raise
                row = dict(case_id=key[0], generation_mode=mode, sample_index=0,
                           task_id=task_id, engine=ENGINE, upstream_commit=COMMIT,
                           record_protocol=RECORD_PROTOCOL, generation=deepcopy(provenance),
                           messages=deepcopy(request["messages"]) + [deepcopy(reply)])
                if error:
                    row["generation_error"] = error
                cache[key] = row
                if append is not None:
                    append(row)
            row = cache[key]
            try:
                check = check_answer(case, row)
            except Exception as exc:
                exc.add_note(f"STaR evaluation: case={key[0]} mode={mode} task={row.get('task_id', '<unassigned>')}")
                raise
            used.add(key)
            ordered.append(row)
            decision = dict(case_id=key[0], generation_mode=mode, **check)
            if case["role"] == "customer" and case.get("stage", "response") == "response":
                prediction = strict_json(row["messages"][-1]["content"])["action"] if check["valid_format"] else None
                decision["action_diagnostics"] = response_diagnostics(case["target"], prediction, valid=check["valid_format"])
                response_attempts[mode].append(dict(target=case["target"], prediction=prediction,
                    status="ok" if check["valid_format"] else "invalid"))
            decisions.append(decision)
            counts = accuracy.setdefault(category, {"accurate": 0, "total": 0})
            counts["total"] += 1
            if check["accepted"]:
                counts["accurate"] += 1
                success.append(index)
                selected.append(row)
        return success

    upstream.eval_batch = eval_batch
    # A tokenizer is injected so the official loop never downloads GPT-2.
    accuracy = upstream.eval_examples(
        [(c.get("stage", c["role"]), c) for c in cases], [], [],
        tokenizer=tokenizer if tokenizer is not None else object())
    require(set(cache) == used, "Unexpected unused attempt; records must match the current run")
    return dict(records=ordered, selected=selected, decisions=decisions, accuracy=accuracy,
                response_metrics={mode: response_metrics(rows) for mode, rows in response_attempts.items()})



def training_rows(cases, selected):
    """Union of correct blind and rationalized outputs, without answer hints."""
    by_id = {c["case_id"]: c for c in cases}
    release_id = digest([(c["case_id"], c["student_request"], c["target"], c.get("action_match_policy", "exact")) for c in cases])
    result = []
    metadata = ("actor_id", "source_request_id", "scene_id", "candidate_item_ids",
                "dataset_manifest_sha256", "evaluation_protocol", "source_response_target",
                "candidate_sampling", "price_policy", "context_sha256", "supervision_source", "scenario", "scenario_provenance")
    for row in selected:
        case = by_id[row["case_id"]]
        result.append({
            **{k: deepcopy(case[k]) for k in metadata if k in case},
            "case_id": case["case_id"], "role": case["role"],
            "stage": case.get("stage", "response" if case["role"] == "customer" else "seller"),
            "source_split": "train", "partition": "fit", "tools": [],
            "messages": deepcopy(case["student_request"]["messages"]) + [deepcopy(row["messages"][-1])],
            "initial_state_id": digest(case["student_request"]["messages"]),
            "trajectory_id": digest([ENGINE, case["student_request"]["messages"], row["messages"][-1]]),
            "record_protocol": RECORD_PROTOCOL, "generation": deepcopy(row["generation"]),
            "teacher_prompt_sha256": digest(row["messages"][:-1]),
            "comparison_id": digest([ENGINE, release_id, case["role"]]),
            "generation_mode": row["generation_mode"], "engine": ENGINE, "upstream_commit": COMMIT,
            "action_match_policy": case.get("action_match_policy", "exact"),
            "exact_action": actions_equal(strict_json(row["messages"][-1]["content"])["action"], case["target"]),
            "response_style": "cot", "sft_objective": "cot", "min_rationale_scenes": 1,
            "rationale_protocol": case["student_request"].get("rationale_protocol"),
            "curation_protocol": ENGINE,
            "action_mode": case.get("action_mode", "single_item" if case["role"] == "customer" else "prices"),
        })
    return result


def preference_candidates(cases, result):
    """Pair successful rationalization with the complete, wrong blind attempt.

    This is an observed-action preference candidate, not a proof that the
    chosen prose is better. Query wording differences need semantic review.
    """
    require(all(c['partition'] == 'fit' and c['source_split'] == 'train' for c in cases),
            'DPO candidates must come from fit training cases')
    exported = {row['case_id']: row for row in training_rows(cases, result['selected'])}
    records = {(row['case_id'], row['generation_mode']): row for row in result['records']}
    checks = {(row['case_id'], row['generation_mode']): row for row in result['decisions']}
    pairs = []
    for case in cases:
        key = case['case_id']
        blind = records.get((key, 'blind'))
        chosen = records.get((key, 'answer_conditioned'))
        if chosen is None or key not in exported:
            continue
        before, after = checks[key, 'blind'], checks[key, 'answer_conditioned']
        if before['accepted'] or not before['valid_format'] or not after['accepted']:
            continue
        row = deepcopy(exported[key])
        row.pop('messages'); row.pop('sft_objective'); row.pop('min_rationale_scenes')
        chosen_id = row.pop('trajectory_id')
        row.update(
            prompt=deepcopy(case['student_request']['messages']),
            chosen=[deepcopy(chosen['messages'][-1])],
            rejected=[deepcopy(blind['messages'][-1])],
            chosen_trajectory_id=chosen_id,
            rejected_trajectory_id=digest([ENGINE, case['student_request']['messages'], blind['messages'][-1]]),
            chosen_task_id=chosen['task_id'], rejected_task_id=blind['task_id'],
            chosen_generation=deepcopy(chosen['generation']), rejected_generation=deepcopy(blind['generation']),
            preference_basis=('scenario_control_action' if case.get('supervision_source') == 'synthetic_runtime' else
                              'observed_query_wording' if case['stage'] == 'query' else 'observed_action_match'),
            preference_status=('semantic_review_needed' if case['stage'] == 'query' and 'query' in case['target']
                               else 'action_preference'),
            preference_scope='Same public student prompt; chosen action matches the recorded supervision target. Prose quality is not ranked.',
        )
        pairs.append(row)
    return pairs
