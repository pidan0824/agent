"""Customer shortlists, structured EKB, and UserMirrorer preference selection.

Both fixed information and autonomous read-only information acquisition are run
on frozen records. Query is always generated separately, with current query and
exposure hidden. Only Response has categorical option entropy. No test export.
"""
import argparse
import asyncio
from collections import defaultdict
from contextlib import ExitStack, closing
from copy import copy, deepcopy
import json
import time
from pathlib import Path
import numpy as np

from agent_simulation.agents.agentic import AgenticOptions
from agent_simulation.data.common import require, sha256, write_json_atomic
from agent_simulation.datasets.customer_candidates import construct_candidates, candidate_coverage
from agent_simulation.datasets.labels import SFTDataset, select_record_ids
from agent_simulation.evaluation.customer_filtering import OptionPredictor, export_training, add_filter_arguments, validate_filter_options
# Re-export established helpers for existing evaluation callers.
from agent_simulation.evaluation.customer_context import (
    ContextCache, CurationTools, budget_history, fixed_response_requests, history_relevance,
)
from agent_simulation.evaluation.trajectories import generate_trajectory, trajectory_messages, OutcomeScorer, score_group, digest
from agent_simulation.evaluation.customer_quality import behavior_stratum
from agent_simulation.evaluation.customer_run import (
    RowJournal, run_lock, task_key, sample_probabilities,
)
from agent_simulation.inference.agentic import AgenticClient
from agent_simulation.inference.requests import load_tokenizer, ContextCapacityError


def observed_action_rows(request, identity, split, dataset_identity, *, bundle=None, policies=None,
                         history_token_budget=None, tokenizer=None, context_cache=None,
                         response_context_protocol="legacy", readable_stage="A", readable_history_policy="budgeted",
                         evidence_display=False, compact_prompt=False):
    """Observed actions use prepared child scenes; explicit raw protocols keep full labels."""
    if split != "train":
        return []
    from agent_simulation.agents.schemas import validate_arguments
    from agent_simulation.agents.agentic import initial_agentic_request
    policies = policies or (("sampled",) if bundle is not None else ("full",))
    # Retrieved inputs can omit positives. Preserve their original full supervision;
    # sampled inputs have explicitly projected child labels and must stay short.
    observed_policies = tuple(dict.fromkeys("sampled" if p == "sampled" else "full" for p in policies))
    result = []
    for stage, policy, adapted, candidate in generation_jobs(request, bundle=bundle, policies=observed_policies):
        binding = CurationTools(adapted, stage, mode="fixed", theory=False,
                               history_token_budget=history_token_budget, tokenizer=tokenizer, context_cache=context_cache,
                               response_context_protocol=response_context_protocol,
                               readable_stage=readable_stage, readable_history_policy=readable_history_policy,
            evidence_display=evidence_display, compact_prompt=compact_prompt)
        schemas, prompt = trajectory_messages(binding, role="customer", stage=stage, theory=False)
        prompt, _, _ = initial_agentic_request(prompt, [], AgenticOptions(max_model_calls=1, theory=False),
            omit_runtime_budget=binding.response_context_protocol == "readable-v1")
        target = deepcopy(adapted[stage + "_target"])
        validate_arguments(target, schemas[0])
        state_id = digest([dataset_identity, identity, stage, prompt])
        single = stage == "response" and policy == "sampled"
        scene_id = str(candidate.get("scene_id", identity)) if candidate else str(identity)
        row = {"role": "customer", "actor_id": adapted[stage + "_input"]["profile"]["user_id"],
               "stage": stage, "source_split": split, "source_request_id": identity,
               "dataset_manifest_sha256": dataset_identity, "initial_state_id": state_id,
               "scene_id": scene_id, "trajectory_id": digest([state_id, target, "observed"]),
               "tools": [], "messages": prompt + [{"role": "assistant", "content": encoded(target)}],
               "target": target, "response_style": "direct",
               "action_mode": "single_item" if single else "multi_item" if stage == "response" else "query",
               "evaluation_protocol": "outcome_conditioned_single_positive" if single else "independent_behavior_prediction",
               "behavior_source": "observed_action; scene-aligned input; no generated rationale"}
        if stage == "response":
            if binding.response_context_protocol == "readable-v1":
                frozen_context = binding.initial_context()
                row.update(context_protocol="readable-v1", readable_stage=frozen_context["readable_stage"],
                           evidence_context=deepcopy(frozen_context))
            row["candidate_item_ids"] = [p["item_id"] for p in binding.displayed]
        if single:
            require(candidate["source_request_id"] == identity and
                    candidate["source_response_target"] == request["response_target"],
                    "Sampled scene differs from original request")
            chosen = candidate["target_item_id"]
            projected = {f: [i for i in request["response_target"][f] if i == chosen]
                         for f in ("clicked_item_ids", "purchased_item_ids")}
            require(target == projected, "Sampled scene target differs from observed action")
            row["source_response_target"] = deepcopy(request["response_target"])
        result.append(row)
    return result


def generation_jobs(request, *, bundle=None, policies=("sampled",), limit=10, encoder=None):
    """One Query per source request; one Response per positive (or empty outcome)."""
    jobs = []
    if bundle is None or bundle.get("query_enabled", True):
        jobs.append(("query", "hidden", deepcopy(request), None))
    for policy in policies:
        if policy == "sampled":
            require(bundle is not None, "Sampled generation requires prepared scenes")
            for scene in bundle["response_scenes"]:
                adapted = deepcopy(scene["request"])
                adapted["response_input"]["response_action_mode"] = "single_item"
                jobs.append(("response", policy, adapted, deepcopy(scene["candidate"])))
        else:
            adapted = deepcopy(request)
            adapted["response_input"], candidate = construct_candidates(
                request["response_input"], policy=policy, limit=limit, encoder=encoder)
            jobs.append(("response", policy, adapted, candidate))
    return jobs


def encoded(value):
    def default(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.generic):
            return obj.item()
        raise TypeError(type(obj).__name__)
    return json.dumps(value, ensure_ascii=False, allow_nan=False, default=default)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--split", choices=["train", "test"], default="train")
    p.add_argument("--request-id", type=int, action="append")
    p.add_argument("--selection", type=Path, help="Complete-Train scene selection; all selected IDs, no count truncation")
    p.add_argument("--count", type=int, default=0, help="Prepared scenes: 0 uses all; raw alternatives require an explicit positive count")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", action="store_true", help="Reuse completed samples under the same run identity")
    p.add_argument("--defer-probabilities", action="store_true", help="Save predictor inputs; score later with customer_scoring")
    p.add_argument("--generation-variants", nargs="+", choices=["strong", "weak"],
                   help="Generate selected branches without requiring the other generator service")
    p.add_argument("--sft-only", action="store_true", help="Generate strong teacher only; skip weak model, option predictor and DPO")
    p.add_argument("--cot-sft", action="store_true",
                   help="Stage fixed teacher outputs for reviewed CoT/action-only comparison; no automatic SFT export")
    p.add_argument("--response-context-protocol", choices=("legacy", "readable-v1"), default="legacy")
    p.add_argument("--evidence-display", action="store_true", help="Input-only candidate evidence and relevance-prioritized history (readable C budgeted)")
    p.add_argument("--compact-prompt", action="store_true", help="Short Customer instructions, independent of evidence display")
    p.add_argument("--readable-stage", choices=("A", "B", "C"), default="A")
    p.add_argument("--readable-history-policy", choices=("frozen", "budgeted"), default="budgeted")
    p.add_argument("--cot-preset", choices=["original", "lightweight"], default="original",
                   help="Lightweight: fixed concise EKB, one sample, 768 tokens, temperature 0; SFT-only or deferred scoring")
    p.add_argument("--scene-concurrency", type=int, help="Bounded concurrent scene arms; default 1, lightweight 4")
    p.add_argument("--teacher-budget", type=int, help="Optional lightweight Train Response scene budget; raw supervision retained")
    p.add_argument("--samples", type=int)
    p.add_argument("--sample-concurrency", type=int, default=2)
    p.add_argument("--history-token-budget", type=int,
                   help="Fixed-mode history contribution token limit; lightweight defaults to 2048")
    p.add_argument("--scenes", type=Path, help="Prepared sampled scenes from datasets.customer_scenes")
    p.add_argument("--candidate-policies", nargs="+", choices=["sampled", "full", "retrieved"], default=["sampled"])
    p.add_argument("--candidate-count", type=int, default=10)
    p.add_argument("--modes", nargs="+", choices=["fixed", "autonomous"], default=["fixed"])
    p.add_argument("--strong-url", default="http://127.0.0.1:8001/v1")
    p.add_argument("--strong-model", default="Qwen3-32B")
    p.add_argument("--strong-tokenizer", type=Path, default=Path("models/Qwen3-32B"))
    p.add_argument("--weak-url", default="http://127.0.0.1:8002/v1")
    p.add_argument("--weak-model", default="Qwen3.5-9B")
    p.add_argument("--weak-tokenizer", type=Path, default=Path("models/Qwen3.5-9B"))
    p.add_argument("--predictor-url", help="Optional independent trained behavior predictor endpoint")
    p.add_argument("--predictor-model")
    p.add_argument("--predictor-tokenizer", type=Path)
    p.add_argument("--bge-path", type=Path, default=Path("models/bge-small-zh-v1.5"))
    p.add_argument("--bge-device", default="cuda", help="BGE device for retrieval and Query scoring; honor CUDA_VISIBLE_DEVICES")
    p.add_argument("--stream-timing", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--temperature", type=float)
    p.add_argument("--max-new-tokens", type=int)
    p.add_argument("--max-model-calls", type=int, default=6)
    p.add_argument("--max-tool-calls", type=int, default=8)
    p.add_argument("--context-limit", type=int, default=16384)
    p.add_argument("--query-min", type=float, default=.7)
    p.add_argument("--response-min", type=float, default=.8)
    p.add_argument("--max-pairs", type=int, default=10000)
    p.add_argument("--filter-column", choices=["diff_model_uncertainty", "diff_all_uncertainty", "diff_data_uncertainty", "teacher_entropy", "teacher_logloss"], default="diff_model_uncertainty")
    p.add_argument("--sampling-column", choices=["entropy", "logloss"], default="entropy")
    p.add_argument("--ascending", action="store_true")
    p.add_argument("--response-styles", nargs="+", choices=["ekb", "direct"], help="Matched frozen-scene comparison; defaults to ekb, or direct with --no-theory")
    p.add_argument("--evaluation-only", action="store_true", help="Report all attempts without exporting training rows")
    p.add_argument("--theory", action=argparse.BooleanOptionalAction, default=True)
    add_filter_arguments(p)
    return p


def summarize(records, candidate_records):
    groups = defaultdict(list)
    for row in records:
        groups[(row["stage"], row["mode"], row["policy"], row["variant"],
                row.get("response_style", "ekb"), row.get("dataset", "unknown"),
                row.get("choice_cnt"),
                behavior_stratum(row["trajectory"]["target"]) if row["stage"] == "response" else "query",
                behavior_stratum(row["trajectory"].get("source_response_target", row["trajectory"]["target"]))
                    if row["stage"] == "response" else "query")].append(row)
    result = []
    response_groups = defaultdict(list)
    for key, rows in groups.items():
        valid = [r for r in rows if r["trajectory"]["status"] == "ok"]
        item = dict(zip(["stage", "mode", "policy", "variant", "response_style", "domain", "candidate_count", "behavior_group", "source_behavior_group"], key))
        item.update(total=len(rows), valid=len(valid), invalid=len(rows)-len(valid),
                    tool_calls=sum(len(r["trajectory"]["trace"].get("tools", [])) for r in rows))
        for field in ["direct_score", "argmax_score", "sampled_score", "mean_item_entropy_bits", "direct_click_f1", "direct_purchase_f1", "direct_click_recall", "direct_purchase_recall", "direct_exact_match", "logloss"]:
            values = [r[field] for r in valid if r.get(field) is not None]
            item[field] = float(np.mean(values)) if values else None
            item[field + "_count"] = len(values)
            if field.startswith("direct_") and not field.endswith("_recall") and values:
                item[field + "_all_attempts"] = float(sum(values) / len(rows))
        empty = [r for r in rows if r["stage"] == "response" and
                 not r["trajectory"].get("target", {}).get("clicked_item_ids")]
        item["no_click_count"] = len(empty)
        item["no_click_accuracy_all_attempts"] = (sum(r["trajectory"]["status"] == "ok" and
            not r["trajectory"]["final_action"]["clicked_item_ids"] for r in empty) / len(empty)) if empty else None
        if key[0] == "response":
            from agent_simulation.evaluation.customer_request_metrics import response_with_baseline
            response_groups[(key[1], key[2], key[3], key[4], key[5])].extend(rows)
            item["response_metrics"] = response_with_baseline(
                {"target": r["trajectory"]["target"], "prediction": r["trajectory"].get("final_action"),
                 "status": r["trajectory"]["status"]} for r in rows)
        item["evidence_passed"] = sum(r["trajectory"].get("evidence_quality", {}).get("accepted", False) for r in valid)
        result.append(item)
    global_response = []
    for key, rows in response_groups.items():
        item = dict(zip(["mode", "policy", "variant", "response_style", "domain"], key))
        item.update(response_with_baseline(
            {"target": r["trajectory"]["target"], "prediction": r["trajectory"].get("final_action"),
             "status": r["trajectory"]["status"]} for r in rows))
        global_response.append(item)
    return {"arms": result, "response_metrics": global_response, "candidate_coverage": candidate_records,
            "interpretation": "Frozen-scene generation and retention diagnostics; this entry point constructs training trajectories.",
            "entropy_protocol": "One common predictor: sampled single-item lists use joint 1+3N actions "
                "(bits/decision); full/retrieved use factorized four-state item marginals (bits/item). "
                "Never aggregate those losses. Query has no categorical entropy.",
            "recall_protocol": "Recall is null when the true head is empty; report no-click exact match separately. "
                "Metrics cover all generated attempts, not outcome-selected samples."}


def main(argv=None):
    args = parser().parse_args(argv)
    from agent_simulation.evaluation.customer_generation import resolve_generation_options, bounded_map, budget_scenes
    resolve_generation_options(args)
    if args.cot_sft:
        require(args.sft_only and args.split == "train" and not args.evaluation_only
                and args.modes == ["fixed"] and args.theory
                and args.response_styles in (None, ["ekb"]) and args.teacher_budget != 0,
                "CoT SFT requires fixed Train strong EKB generation and a nonzero teacher budget")
    validate_filter_options(query_min=args.query_min, response_min=args.response_min,
        click_min=args.click_min, purchase_min=args.purchase_min, max_pairs=args.max_pairs,
        logloss_min_gap=args.logloss_min_gap, action_min_gap=args.action_min_gap)
    require(args.samples > 0 and args.sample_concurrency > 0 and args.count >= 0 and args.candidate_count > 0, "Positive sample/list counts required")
    require(args.samples == 1 or args.temperature > 0, "Repeated sampling requires nonzero temperature")
    require(len(set(args.modes)) == len(args.modes) and len(set(args.candidate_policies)) == len(args.candidate_policies), "Duplicate comparison arms")
    require(args.output.exists() if args.resume else not args.output.exists(),
            "Resume needs an existing run; new runs need a new output directory")
    require(not (args.defer_probabilities and args.sft_only), "Deferred scoring is for the full strong/weak path")
    require(not args.generation_variants or
            (len(set(args.generation_variants)) == len(args.generation_variants)
             and args.defer_probabilities and not args.sft_only),
            "Separate generator branches require deferred probabilities without --sft-only")
    prepared = {}
    if "sampled" in args.candidate_policies:
        require(args.scenes is not None, "Prepare sampled scenes first: python -m agent_simulation.datasets.customer_scenes")
        from agent_simulation.datasets.customer_scenes import read_scenes
        prepared, _ = read_scenes(args.scenes, dataset=args.dataset, split=args.split)
        require(prepared, "No prepared scenes survived; inspect skipped.jsonl")
    require(not (args.selection and (args.request_id or args.scenes)),
            "Use selection, prepared scenes, or explicit request IDs separately")
    selected_ids, selection_manifest = None, None
    if args.selection:
        from agent_simulation.datasets.customer_selection import read_selection
        selected_ids, selection_manifest = read_selection(args.selection, dataset=args.dataset, split=args.split)
        require(args.count == 0, "Selection already fixes the budget; omit --count")
    require(prepared or selected_ids or args.count > 0, "Raw protocols require --selection or a positive --count")
    require(all(v is None for v in (args.predictor_url,args.predictor_model,args.predictor_tokenizer))
            or all(v is not None for v in (args.predictor_url,args.predictor_model,args.predictor_tokenizer)),
            "Supply predictor URL, model and tokenizer together")
    args.output.mkdir(parents=True, exist_ok=args.resume)
    require(0 <= args.query_min <= 1 and 0 <= args.response_min <= 1, "Quality thresholds must be in [0,1]")
    scorer = OutcomeScorer(args.bge_path, bge_device=args.bge_device)
    styles = args.response_styles or (["ekb"] if args.theory else ["direct"])
    require(len(set(styles)) == len(styles), "Duplicate response styles")
    records, coverage, observed = [], [], []
    with ExitStack() as resources:
        resources.enter_context(run_lock(args.output))
        data = resources.enter_context(closing(SFTDataset(args.dataset, args.strong_tokenizer)))
        ids = selected_ids or args.request_id or ((sorted(prepared)[:args.count] if args.count else sorted(prepared)) if prepared else select_record_ids(
            data.catalog.connection, args.dataset, "customer", args.split, args.count, args.seed))
        require(not prepared or set(ids) <= set(prepared), "Request missing from prepared scenes")
        require(ids and len(ids) == len(set(ids)), "Empty or duplicate request IDs")
        members = {r[0] for r in data.catalog.connection.execute(
            "SELECT session_id FROM read_parquet(?) WHERE session_id IN (SELECT unnest(?::BIGINT[]))",
            [str(args.dataset / "customer" / args.split / "labels.parquet"), ids]).fetchall()}
        require(members == set(ids), "Request not in selected release split")
        models = {}
        checked_models = set()
        model_specs = [("strong", args.strong_url, args.strong_model, args.strong_tokenizer),
                       ("weak", args.weak_url, args.weak_model, args.weak_tokenizer)]
        active_specs = [] if args.teacher_budget == 0 else model_specs[:1] if args.sft_only else model_specs
        if args.generation_variants:
            active_specs = [spec for spec in active_specs if spec[0] in args.generation_variants]
        for variant, url, name, path in active_specs:
            models[variant] = resources.enter_context(closing(AgenticClient(url, name,
                data.tokenizer if variant == "strong" else load_tokenizer(path, local_files_only=True),
                temperature=args.temperature, max_new_tokens=args.max_new_tokens, seed=args.seed,
                context_limit=args.context_limit, stream=args.stream_timing,
                log_path=args.output / (variant + "-calls-" + str(time.time_ns()) + ".jsonl"))))
        predictor_client = models.get("weak")
        if not args.sft_only and not args.defer_probabilities and args.predictor_model is not None:
            predictor_client = resources.enter_context(closing(AgenticClient(args.predictor_url,args.predictor_model,
                load_tokenizer(args.predictor_tokenizer,local_files_only=True), context_limit=args.context_limit,
                max_new_tokens=1)))
        predictor = OptionPredictor(predictor_client, context_limit=args.context_limit) if not args.sft_only and not args.defer_probabilities else None
        encoder = None
        if "retrieved" in args.candidate_policies:
            from agent_simulation.agents.retrieval.bge_encoder import bge_encoder
            encoder, _ = bge_encoder(args.bge_path, device=args.bge_device)
        manifest = {"schema": "customer-usermirrorer-curation-v3", "args": {k:v for k,v in vars(args).items() if k not in ("resume", "scene_concurrency", "sample_concurrency")}, "request_ids": ids,
                    "dataset_manifest_sha256": sha256(args.dataset / "manifest.json"),
                    "scenes_manifest_sha256": sha256(args.scenes / "manifest.json") if prepared else None,
                    "source_sha256": {name: sha256(Path(__file__).parents[1] / name) for name in (
                        "evaluation/customer_curation.py", "evaluation/customer_generation.py", "evaluation/customer_context.py", "evaluation/customer_cot.py",
                        "evaluation/customer_background.py", "evaluation/customer_readable.py", "evaluation/micro/customer_agentic.py",
                        "agents/prompts/customer_agentic.py", "evaluation/customer_filtering.py", "evaluation/customer_quality.py",
                        "evaluation/customer_evidence.py", "evaluation/customer_contract.py", "evaluation/trajectories.py",
                        "datasets/customer_candidates.py", "agents/prompts/customer_ekb.py", "inference/agentic.py",
                        "inference/vllm.py", "evaluation/customer_run.py")},
                    "selection_manifest_sha256": sha256(args.selection / "manifest.json") if args.selection else None,
                    "selection_population": selection_manifest["population"] if selection_manifest else None,
                    "evaluation_protocol": "A: independent Query; Response conditioned on recorded Query and frozen candidates. Not end-to-end simulation.",
                    "response_styles": styles, "evaluation_only": args.evaluation_only,
                    "author_provenance": json.loads((Path(__file__).parents[1] / "vendor/usermirrorer/PROVENANCE.json").read_text()),
                    "target_isolation": "Author scene construction uses target insertion offline. Generator/predictor receive frozen inputs, never current action labels or positive positions.",
                    "candidate_protocol": "Author outcome-conditioned scenes by default. full/retrieved remain explicit alternative protocols.",
                    "historical_test_use": "Existing project checkpoints may have used test for model selection; this is not a fresh blind test."}
        def path_json(obj):
            if isinstance(obj, Path): return str(obj)
            raise TypeError(type(obj).__name__)
        manifest = json.loads(json.dumps(manifest, default=path_json))
        manifest_path = args.output / "manifest.json"
        if args.resume:
            require(json.loads(manifest_path.read_text()) == manifest, "Resume identity mismatch")
        else:
            write_json_atomic(manifest_path, manifest)
        generated = resources.enter_context(closing(RowJournal(args.output / "generated.jsonl")))
        probabilities = resources.enter_context(closing(RowJournal(args.output / "probabilities.jsonl")))
        (args.output / "completed.json").unlink(missing_ok=True)
        context_cache = ContextCache()

        def scene_jobs():
            for identity in ids:
                request = prepared[identity]["request"] if prepared else data.catalog.request(identity, all_prior=True)
                actor = request["query_input"]["profile"]["user_id"]
                for stage, policy, adapted, candidate in generation_jobs(request,
                        bundle=prepared.get(identity), policies=args.candidate_policies,
                        limit=args.candidate_count, encoder=encoder):
                    if (args.sft_only or (args.defer_probabilities and args.cot_preset == "lightweight")) \
                            and args.split == "train" and not args.evaluation_only and stage == "query":
                        continue  # Retain raw Query without paying for a teacher call.
                    for mode in args.modes:
                        for style in styles if stage == "response" else ["direct"]:
                            yield identity, actor, stage, policy, adapted, candidate, mode, style

        async def generate_arm(job):
            identity, actor, stage, policy, adapted, candidate, mode, style = job
            scene_identity = candidate.get("scene_id", identity) if candidate else identity
            use_theory = stage == "response" and style == "ekb"
            binding = CurationTools(adapted, stage, mode=mode, theory=use_theory,
                                   concise=args.cot_preset == "lightweight",
                                   history_token_budget=args.history_token_budget, tokenizer=data.tokenizer,
                                   context_cache=context_cache, response_context_protocol=args.response_context_protocol,
                                   readable_stage=args.readable_stage, readable_history_policy=args.readable_history_policy,
                    evidence_display=args.evidence_display, compact_prompt=args.compact_prompt)
            options = AgenticOptions(max_model_calls=1 if mode == "fixed" else args.max_model_calls,
                                     max_tool_calls=args.max_tool_calls, theory=use_theory)
            async def one(sample):
                variant, model, index = sample
                # Immutable per-sample seed; HTTP transport/tokenizer may
                # be shared, but the mutable seed must never be shared.
                sampled_model = copy(model)
                sampled_model.seed = args.seed + index
                header = {"stage": stage, "mode": mode, "policy": policy, "variant": variant, "tid": index,
                    "cid": digest([scene_identity, mode, policy, style, binding.fingerprint]),
                    "response_style": style, "evaluation_protocol": "independent_behavior_prediction",
                    "dataset": "KuaiSearch/" + (candidate["domain"] if candidate else "Query"),
                    "source_split": args.split, "prob": None}
                key = task_key(header)
                saved = generated.get(key)
                if saved is None:
                    if variant not in checked_models:
                        model.check_models()
                        checked_models.add(variant)
                    trajectory = await generate_trajectory(binding, sampled_model, role="customer",
                        actor_id=actor, stage=stage, record_id=scene_identity, source_split=args.split,
                        catalog_identity=manifest["dataset_manifest_sha256"], options=options, sample_index=index)
                    trajectory["source_request_id"] = identity
                    trajectory["dataset_manifest_sha256"] = manifest["dataset_manifest_sha256"]
                    trajectory["scene_id"] = str(scene_identity)
                    row = {**header, "task_id": key, "trajectory": trajectory}
                    if args.defer_probabilities and stage == "response":
                        row["probability_context"] = binding.initial_context()
                        row["probability_context_sha256"] = digest(row["probability_context"])
                    # Save before predictor calls/group scoring so failures never discard generation.
                    generated.append(row)
                else:
                    row = saved
                    trajectory = row["trajectory"]
                if predictor is not None and stage == "response" and trajectory["status"] == "ok":
                    cached = probabilities.get(key)
                    if cached is None:
                        cached = {"task_id": key}
                        try:
                            if "predictor" not in checked_models:
                                predictor_client.check_models()
                                checked_models.add("predictor")
                            cached["raw_item_probabilities"] = await asyncio.to_thread(predictor.score, binding, trajectory)
                        except ContextCapacityError as error:
                            cached["probability_error"] = str(error)
                        probabilities.append(cached)
                    row.update(cached)
                print(identity, stage, policy, mode, variant, index, trajectory["status"], flush=True)
                return row
            samples = ((variant, model, index) for variant, model in models.items()
                       for index in range(args.samples))
            pending = [row async for row in bounded_map(one, samples, args.sample_concurrency)]
            # Completion order must not change within-scene duplicate/tie selection.
            variant_order = {variant: order for order, variant in enumerate(models)}
            pending.sort(key=lambda row: (variant_order[row["variant"]], row["tid"]))
            return job, pending

        if not args.evaluation_only:
            for identity in ids:
                request = prepared[identity]["request"] if prepared else data.catalog.request(identity, all_prior=True)
                observed.extend(observed_action_rows(request, identity, args.split,
                    manifest["dataset_manifest_sha256"], bundle=prepared.get(identity),
                    policies=args.candidate_policies, history_token_budget=args.history_token_budget,
                    tokenizer=data.tokenizer, context_cache=context_cache,
                    response_context_protocol=args.response_context_protocol, readable_stage=args.readable_stage,
                    readable_history_policy=args.readable_history_policy,
                    evidence_display=args.evidence_display, compact_prompt=args.compact_prompt))
            observed_text = "".join(encoded(row) + "\n" for row in observed)
            observed_path = args.output / "observed-actions.jsonl"
            if observed_path.exists():
                require(observed_path.read_text() == observed_text, "Observed supervision changed on resume")
            else:
                temporary = observed_path.with_suffix(".tmp")
                temporary.write_text(observed_text)
                temporary.replace(observed_path)
        jobs = scene_jobs()
        budget_report = None
        if args.teacher_budget is not None:
            with (args.output / "teacher-scene-evidence.jsonl").open("w") as audit:
                jobs, budget_report = budget_scenes(jobs, args.teacher_budget, args.seed, audit,
                    history_token_budget=args.history_token_budget, tokenizer=data.tokenizer,
                    context_cache=context_cache, response_context_protocol=args.response_context_protocol,
                    readable_stage=args.readable_stage, readable_history_policy=args.readable_history_policy,
                    evidence_display=args.evidence_display, compact_prompt=args.compact_prompt)
            (args.output / "teacher-budget.json").write_text(encoded(budget_report) + "\n")

        with (args.output / "records.jsonl").open("w") as output:
            async def generate_all():
                async for job, pending in bounded_map(generate_arm, jobs, args.scene_concurrency):
                    identity, actor, stage, policy, adapted, candidate, mode, style = job
                    # Score only after every sample and predictor call for this arm has finished.
                    target = adapted[stage + "_target"]
                    if candidate and "source_response_target" in candidate:
                        for row in pending:
                            row["trajectory"]["source_response_target"] = deepcopy(candidate["source_response_target"])
                    score_group([r["trajectory"] for r in pending], target, scorer,
                                query_min=args.query_min,response_min=args.response_min,
                                click_min=args.click_min,purchase_min=args.purchase_min)
                    if stage == "response":
                        status = candidate_coverage(candidate, target)
                        coverage.append({"request_id": identity, "mode": mode, **candidate, **status})
                    for row in pending:
                        t = row["trajectory"]
                        if t["status"] == "ok":
                            row["direct_score"] = t["score"]
                            if stage == "response":
                                row["direct_click_f1"] = t["outcome_metrics"]["clicked_item_ids_f1"]
                                row["direct_purchase_f1"] = t["outcome_metrics"]["purchased_item_ids_f1"]
                                row["direct_click_recall"] = t["outcome_metrics"]["clicked_item_ids_recall"]
                                row["direct_purchase_recall"] = t["outcome_metrics"]["purchased_item_ids_recall"]
                                row["direct_exact_match"] = all(set(t["final_action"][field]) == set(target[field])
                                    for field in ("clicked_item_ids", "purchased_item_ids"))
                        if stage == "response":
                            row.update(reachable=status["reachable"], behavior_group=status["behavior_group"],
                                       choice_cnt=candidate["candidate_count"])
                            if row.get("raw_item_probabilities"):
                                sample_probabilities(row, row.pop("raw_item_probabilities"), args.seed, scorer)
                        output.write(encoded(row) + "\n"); output.flush()
                        records.append(row)
            asyncio.run(generate_all())
        records.sort(key=lambda row: (row["cid"], row["variant"], row["tid"]))
        (args.output / "records.jsonl").write_text("".join(encoded(row) + "\n" for row in records))
        if args.cot_sft:
            from agent_simulation.evaluation.customer_cot import write_review_audit
            exported = {"cot_sft": write_review_audit(records, observed, args.output)}
        else:
            exported = {} if args.evaluation_only or args.defer_probabilities else export_training(records,args.output,
                observed_actions=observed, sft_only=args.sft_only, max_pairs=args.max_pairs,filter_column=args.filter_column,
                sampling_column=args.sampling_column,ascending=args.ascending,
                query_min=args.query_min,response_min=args.response_min,click_min=args.click_min,purchase_min=args.purchase_min,
                pair_protocol=args.pair_protocol,logloss_min_gap=args.logloss_min_gap,action_min_gap=args.action_min_gap,
                selection_protocol=args.preference_selection_protocol)
        review_rows, reviewed_keys = [], set()
        for row in records:
            t = row["trajectory"]
            key = (row["variant"], t.get("source_request_id"))
            if t["stage"] == "response" and t.get("response_style") == "ekb" and t["status"] == "ok" and key not in reviewed_keys and len(review_rows) < 20:
                reviewed_keys.add(key)
                review_rows.append({"trajectory_id": t["trajectory_id"], "source_request_id": t.get("source_request_id"),
                    "variant": row["variant"], "rationale": t["rationale"], "action": t["final_action"],
                    "messages": t["messages"], "verdict": "pending",
                    "review_focus": ["unsupported preference", "click vs purchase", "missing facts", "action consistency"]})
        (args.output / "semantic-review.jsonl").write_text("".join(encoded(r) + "\n" for r in review_rows))
        report = summarize(records, coverage)
        from agent_simulation.evaluation.customer_request_metrics import request_metrics
        request_report = request_metrics(records)
        (args.output / "request-metrics.json").write_text(encoded(request_report) + "\n")
        report["request_level_protocols"] = sorted({r["protocol"] for r in request_report})
        report.update(exported)
        report["teacher_budget"] = budget_report
        report.update(split=args.split, filtering={"metric":args.filter_column,"sampling":args.sampling_column,
            "selection_protocol":args.preference_selection_protocol,
            "groups":["domain","candidate_count","observed_behavior_group"],"all_raw_rows_retained":True,
            "test_training_export":False})
        (args.output / "report.json").write_text(encoded(report)+"\n")
        write_json_atomic(args.output / "completed.json", {
            "status": "generated_pending_probabilities" if args.defer_probabilities else "complete",
            "records": len(records), "records_sha256": sha256(args.output / "records.jsonl")})
        print(encoded({k:v for k,v in report.items() if k != "candidate_coverage"}), flush=True)


if __name__ == "__main__":
    main()
