"""Opt-in STaR curation: offline prepare/plan/export; only 'run' calls an existing service."""

import argparse
from collections import Counter
from contextlib import closing
from copy import deepcopy
import json
from pathlib import Path

from agent_simulation.data.common import require, rows, sha256
from agent_simulation.evaluation.star_curation import (
    VERSION,
    LEGACY_VERSION,
    FINITE_VERSION,
    encoded,
    customer_view,
    student_request,
    request_for,
    eligible,
    plan,
    export_rows,
    digest,
)
from agent_simulation.inference.requests import (
    load_tokenizer,
    prompt_tokens,
    input_token_budget,
)

ROOT = Path(__file__).resolve().parents[1]


def read_rows(path):
    return [
        json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()
    ]


def write_rows(path, values):
    with Path(path).open("x") as out:
        for value in values:
            out.write(encoded(value) + "\n")


def write_json(path, value):
    with Path(path).open("x") as out:
        out.write(
            json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        )


def new_directory(path):
    path = Path(path).resolve()
    require(path.is_relative_to(ROOT), "Output must stay inside this project")
    path.mkdir(parents=True, exist_ok=False)
    return path


def distribution(values):
    import numpy as np

    return (
        {
            "n": len(values),
            "median": float(np.median(values)),
            "p90": float(np.percentile(values, 90)),
            "max": max(values),
        }
        if values
        else {"n": 0}
    )


def rebuild(case):
    """Recheck the frozen sidecar before planning or exporting."""
    protocol = case["student_request"].get("rationale_protocol", LEGACY_VERSION)
    if case["role"] == "customer":
        view = customer_view(
            case["source_input"],
            case["exposures"],
            session_id=case["source_request_id"],
        )
        request = student_request(view, "customer", protocol=protocol)
    else:
        from agent_simulation.evaluation.seller_readable import readable_view
        from experiments.cot_sft_pilot import decision_request

        view = readable_view(case["context"])
        request = student_request(
            view, "seller", decision_request(case, "concise"), protocol=protocol
        )
    require(
        case["view"] == view and case["student_request"] == request,
        "Frozen context/request changed",
    )
    if protocol in (FINITE_VERSION, VERSION):
        for properties in (
            lambda r: r["final_schema"]["properties"],
            lambda r: r["final_schema"]["properties"]["rationale"]["properties"],
        ):
            require(
                list(properties(case["student_request"])) == list(properties(request)),
                "V2 decoder property order changed",
            )
    from agent_simulation.agents.schemas import validate_arguments

    validate_arguments(case["target"], request["final_schema"]["properties"]["action"])


def load_release(directory):
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text())
    require(
        manifest["protocol"] in (LEGACY_VERSION, FINITE_VERSION, VERSION),
        "Wrong curation protocol",
    )
    require(
        sha256(directory / "cases.jsonl") == manifest["cases_sha256"],
        "Frozen cases hash changed",
    )
    cases = read_rows(directory / "cases.jsonl")
    require(len({c["case_id"] for c in cases}) == len(cases), "Repeated case ID")
    for case in cases:
        rebuild(case)
    return cases, manifest


def prepare(args):
    from agent_simulation.data.catalog import Catalog
    from agent_simulation.evaluation.customer_context import fixed_response_requests
    from agent_simulation.evaluation.seller_readable import readable_view
    from experiments.cot_sft_pilot import decision_request

    require(
        0 < args.max_new_tokens < args.context_limit, "Invalid context/output budget"
    )
    require(args.k > 0 and args.fallback_k > 0, "Positive sample counts required")
    protocol = getattr(args, "rationale_protocol", VERSION)
    out = new_directory(args.output)
    tokenizer = load_tokenizer(args.tokenizer, local_files_only=True)
    cases, details, price_counts = [], [], Counter()
    customer_sources = [
        (partition, args.customer / partition / "scenes.jsonl")
        for partition in ("fit", "dev")
    ]
    sources = {str(p): sha256(p) for _, p in customer_sources}
    sources[str(args.seller)] = sha256(args.seller)
    bundles = [
        (partition, path, row)
        for partition, path in customer_sources
        for row in read_rows(path)
    ]
    request_ids = sorted(
        {
            child["request"]["session_id"]
            for _, _, row in bundles
            for child in row["response_scenes"]
        }
    )
    with closing(Catalog(args.catalog)) as catalog:
        # Only price/identity columns: outcome flags are deliberately absent.
        prices = rows(
            catalog.connection,
            """
            SELECT r.session_id,r.user_id,r.time_index,o.item_id,o.price_raw
            FROM ranking_observations o JOIN requests r ON r.session_id=o.session_id
            WHERE r.session_id IN (SELECT unnest(?::BIGINT[])) AND r.split='train'
              AND o.source_split='train' AND o.time_index=r.time_index
        """,
            [request_ids],
        )
    exposure = {}
    for row in prices:
        key = (row["session_id"], row["item_id"])
        require(key not in exposure, "Duplicate exposure price")
        exposure[key] = row
    for partition, path, bundle in bundles:
        for child in bundle["response_scenes"]:
            raw, candidate = child["request"], child["candidate"]
            require(
                candidate["candidate_protocol_version"] == "interaction-matched-v1",
                "Need matched shortlists",
            )
            inp = deepcopy(raw["response_input"])
            ids = [p["item_id"] for p in inp["displayed_items"]]
            require(ids == candidate["candidate_item_ids"], "Candidate order changed")
            seen = [exposure[(raw["session_id"], item)] for item in ids]
            view = customer_view(inp, seen, session_id=raw["session_id"])
            request = student_request(view, "customer", protocol=protocol)
            target = deepcopy(raw["response_target"])
            case = dict(
                case_id="response:" + candidate["scene_id"],
                scene_id=candidate["scene_id"],
                role="customer",
                stage="response",
                actor_id=inp["profile"]["user_id"],
                source_request_id=raw["session_id"],
                source_split="train",
                partition=partition,
                candidate_item_ids=ids,
                target=target,
                source_input=inp,
                exposures=seen,
                view=view,
                student_request=request,
                dataset_manifest_sha256=sources[str(path)],
            )
            rebuild(case)
            # Same frozen shortlists, prior evidence-display + compact input, no teacher calls.
            _, previous = fixed_response_requests(
                inp,
                tokenizer=tokenizer,
                history_token_budget=2048,
                response_context_protocol="readable-v1",
                readable_stage="C",
                readable_history_policy="budgeted",
                evidence_display=True,
                compact_prompt=True,
            )
            old_request = previous["ekb"]
            from agent_simulation.evaluation.evidence_assessment import (
                assessment_student_request,
            )

            old_request = assessment_student_request(old_request, "customer")
            count = len(prompt_tokens(request["messages"], [], tokenizer))
            old_count = len(prompt_tokens(old_request["messages"], [], tokenizer))
            history_count = len(
                tokenizer.encode(
                    encoded(
                        {
                            k: view[k]
                            for k in (
                                "history_events",
                                "prior_interacted_products",
                                "other_history_summary",
                            )
                        }
                    ),
                    add_special_tokens=False,
                )
            )
            conditioned_count = len(
                prompt_tokens(
                    request_for(case, "answer_conditioned")["messages"], [], tokenizer
                )
            )
            for old, current in zip(
                inp["displayed_items"], view["candidate_context"], strict=True
            ):
                price_counts["candidate_occurrences"] += 1
                price_counts[
                    "known" if current["price_raw"] is not None else "unknown"
                ] += 1
                price_counts["changed_from_prior"] += current["price_raw"] != old.get(
                    "price_raw"
                )
            behavior = (
                "click_purchase"
                if target["clicked_item_ids"] and target["purchased_item_ids"]
                else (
                    "click_only"
                    if target["clicked_item_ids"]
                    else (
                        "purchase_only" if target["purchased_item_ids"] else "no_action"
                    )
                )
            )
            case["stratum"] = behavior
            details.append(
                dict(
                    case_id=case["case_id"],
                    role="customer",
                    partition=partition,
                    stratum=behavior,
                    old_input_tokens=old_count,
                    input_tokens=count,
                    conditioned_input_tokens=conditioned_count,
                    history_tokens=history_count,
                    retained_history_events=len(view["history_events"]),
                    retained_snapshot_products=len(
                        view["prior_interacted_products"]["products"]
                    ),
                    folded=view["other_history_summary"],
                    candidate_count=len(ids),
                )
            )
            cases.append(case)
    for raw in read_rows(args.seller):
        view = readable_view(raw["context"])
        old_request = decision_request(raw, "concise")
        case = {
            **raw,
            "view": view,
            "student_request": student_request(
                view, "seller", old_request, protocol=protocol
            ),
        }
        rebuild(case)
        count = len(prompt_tokens(case["student_request"]["messages"], [], tokenizer))
        old_count = len(prompt_tokens(old_request["messages"], [], tokenizer))
        conditioned_count = len(
            prompt_tokens(
                request_for(case, "answer_conditioned")["messages"], [], tokenizer
            )
        )
        details.append(
            dict(
                case_id=case["case_id"],
                role="seller",
                partition=case["partition"],
                stratum=case["stratum"],
                input_tokens=count,
                old_input_tokens=old_count,
                conditioned_input_tokens=conditioned_count,
            )
        )
        cases.append(case)
    require(len({c["case_id"] for c in cases}) == len(cases), "Duplicate prepared case")
    write_rows(out / "cases.jsonl", cases)
    write_rows(out / "input-comparison.jsonl", details)
    fit = [c for c in cases if c["partition"] == "fit"]
    jobs = plan(fit, k=args.k, fallback_k=args.fallback_k, seed=args.seed)
    write_rows(
        out / "blind-plan.jsonl",
        ({k: v for k, v in j.items() if k != "request"} for j in jobs),
    )
    capacity = [
        d["case_id"]
        for d in details
        if d["conditioned_input_tokens"]
        > min(
            args.context_limit - args.max_new_tokens,
            input_token_budget(args.max_new_tokens),
        )
    ]
    manifest = dict(
        protocol=protocol,
        sources=sources,
        cases_sha256=sha256(out / "cases.jsonl"),
        k=args.k,
        fallback_k=args.fallback_k,
        seed=args.seed,
        temperature=0.7,
        context_limit=args.context_limit,
        max_new_tokens=args.max_new_tokens,
        tokenizer=str(args.tokenizer),
        training_partition="fit",
        candidate_protocol="interaction-matched-v1",
        price_policy="same-request exposure",
        history_policy="all relevant frozen history, unrelated category counts; no silent truncation",
        fallback_rule="all blind attempts complete; none pass exact action and mechanical checks",
        capacity_blocked=capacity,
        model_calls=0,
        training_steps=0,
    )
    write_json(out / "manifest.json", manifest)
    report = dict(
        protocol=protocol,
        price_counts=dict(price_counts),
        context_capacity_blocked=len(capacity),
        inputs_exceeding_16k_with_output=sum(
            d["conditioned_input_tokens"] + args.max_new_tokens > 16384 for d in details
        ),
        input_distribution={
            role: {
                key: distribution([d[key] for d in details if d["role"] == role])
                for key in (
                    "old_input_tokens",
                    "input_tokens",
                    "conditioned_input_tokens",
                )
            }
            for role in ("customer", "seller")
        },
        history_distribution=distribution(
            [d["history_tokens"] for d in details if d["role"] == "customer"]
        ),
        strata=dict(
            Counter(
                c["role"] + ":" + c["partition"] + ":" + c["stratum"] for c in cases
            )
        ),
        fit_cases=len(fit),
        planned_blind_calls=len(jobs),
        maximum_fallback_calls=sum(eligible(c) for c in fit) * args.fallback_k,
        seller_keep_action_only=sum(
            c["role"] == "seller" and not eligible(c) for c in fit
        ),
        source_and_rebuild_checks=len(cases),
        labels_used_in_view=False,
        note="Input audit only; no new rationale, quality or model-effect estimate.",
    )
    write_json(out / "report.json", report)
    examples = out / "examples"
    examples.mkdir()
    selected = [
        c
        for c in cases
        if c["role"] == "customer"
        and ("125619" in c["case_id"] or "外套" in c["view"]["query"])
    ]
    for i, c in enumerate(selected[:8]):
        write_json(examples / f"{i}-student.json", c["student_request"])
    print(json.dumps(report, ensure_ascii=False))


def decoder_contract(client):
    """Check the actual server setting: this vLLM ignores the per-request flag."""
    response = client.http.get("../server_info", params={"config_format": "json"})
    response.raise_for_status()
    config = response.json()["vllm_config"]["structured_outputs_config"]
    require(
        config.get("backend") == "xgrammar"
        and config.get("disable_any_whitespace") is True,
        "STaR v2 requires vLLM xgrammar with disable_any_whitespace=true",
    )
    return {"backend": config["backend"], "disable_any_whitespace": True}


def run(args):
    # Explicit inference-only entry; does not start/stop services or manage GPUs.
    from agent_simulation.evaluation.customer_run import RowJournal, run_lock
    from agent_simulation.inference.agentic import AgenticClient
    from agent_simulation.inference.client import ModelOutputError

    cases, manifest = load_release(args.release)
    cases = [c for c in cases if c["partition"] == "fit"]
    require(
        not set(manifest["capacity_blocked"])
        & {c["case_id"] for c in cases if eligible(c)},
        "Input capacity blocked; prepare a supported explicit context limit first",
    )
    identity = {
        key: manifest[key]
        for key in (
            "cases_sha256",
            "k",
            "fallback_k",
            "seed",
            "max_new_tokens",
            "context_limit",
            "tokenizer",
        )
    }
    identity.update(model=args.model, url=args.url, temperature=manifest["temperature"])
    if args.resume:
        out = args.output.resolve()
        require(out.is_relative_to(ROOT), "Run must stay inside project")
        require(
            json.loads((out / "run.json").read_text()) == identity,
            "Resume settings changed",
        )
    else:
        out = new_directory(args.output)
        write_json(out / "run.json", identity)
    tokenizer = load_tokenizer(manifest["tokenizer"], local_files_only=True)
    with run_lock(out), closing(RowJournal(out / "records.jsonl")) as journal, closing(
        AgenticClient(
            args.url,
            args.model,
            tokenizer,
            max_new_tokens=manifest["max_new_tokens"],
            temperature=0.7,
            context_limit=manifest["context_limit"],
            log_path=out / "model-calls.jsonl",
            timeout=args.timeout,
        )
    ) as client:
        client.check_models()
        if any(
            c["student_request"].get("rationale_protocol") in (FINITE_VERSION, VERSION)
            for c in cases
        ):
            contract = decoder_contract(client)
            if (out / "decoder-contract.json").exists():
                require(
                    json.loads((out / "decoder-contract.json").read_text()) == contract,
                    "Decoder changed on resume",
                )
            else:
                write_json(out / "decoder-contract.json", contract)
        while True:
            jobs = plan(
                cases,
                list(journal.rows.values()),
                k=manifest["k"],
                fallback_k=manifest["fallback_k"],
                seed=manifest["seed"],
            )
            if not jobs:
                break
            for job in jobs:
                client.seed = job["seed"]
                task_id = digest(
                    [job["case_id"], job["generation_mode"], job["sample_index"]]
                )
                error = None
                try:
                    reply = client.complete(job["request"], call_id=task_id)
                except ModelOutputError as exc:
                    # A truncated generation is a failed sample, not a successful rationale.
                    reply = exc.raw_output or {"role": "assistant", "content": ""}
                    error = str(exc)
                row = {k: v for k, v in job.items() if k != "request"}
                row.update(
                    task_id=task_id,
                    messages=deepcopy(job["request"]["messages"]) + [reply],
                )
                if error:
                    row["generation_error"] = error
                journal.append(row)


def export(args):
    cases, manifest = load_release(args.release)
    fit = [c for c in cases if c["partition"] == "fit"]
    records = read_rows(args.records)
    result = export_rows(
        fit, records, k=manifest["k"], fallback_k=manifest["fallback_k"]
    )
    out = new_directory(args.output)
    for group, values in result.items():
        if group == "decisions":
            write_rows(out / "decisions.jsonl", values)
        else:
            for role in ("customer", "seller"):
                write_rows(
                    out / f"{role}-{group}.jsonl",
                    [v for v in values if v["role"] == role],
                )
    strata = {c["case_id"]: c["role"] + ":" + c["stratum"] for c in fit}
    report = dict(
        protocol=manifest["protocol"],
        cases_sha256=manifest["cases_sha256"],
        records_sha256=sha256(args.records),
        counts={k: len(v) for k, v in result.items()},
        groups={
            group: dict(Counter(strata[r["case_id"]] for r in values))
            for group, values in result.items()
            if group != "decisions"
        },
        rejection_reasons=dict(
            Counter(reason for d in result["decisions"] for reason in d["reasons"])
        ),
        semantic_status=dict(
            Counter(d["semantic_status"] for d in result["decisions"])
        ),
        note="Mechanical acceptance is not semantic verification; modes exported separately, DPO is blind-only.",
    )
    write_json(out / "manifest.json", report)
    # Every accepted narrative remains available for separate human review.
    write_rows(
        out / "review-queue.jsonl",
        result["sft_blind"] + result["sft_answer_conditioned"],
    )
    print(json.dumps(report, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser(
        "prepare", help="offline input rebuild/token audit, never inference"
    )
    p.add_argument(
        "--customer",
        type=Path,
        default=Path("tmp/interaction-matched-audit-20261128-release"),
    )
    p.add_argument(
        "--seller", type=Path, default=Path("tmp/seller-readable-20261129/cases.jsonl")
    )
    p.add_argument(
        "--catalog", type=Path, default=Path("data/kuaisearch/lite/source/catalog")
    )
    p.add_argument("--tokenizer", default="models/Qwen3-32B")
    p.add_argument(
        "--rationale-protocol",
        choices=(LEGACY_VERSION, FINITE_VERSION, VERSION),
        default=VERSION,
    )
    p.add_argument("--k", type=int, default=8)
    p.add_argument("--fallback-k", type=int, default=1)
    p.add_argument("--seed", type=int, default=20261129)
    p.add_argument("--max-new-tokens", type=int, default=768)
    p.add_argument("--context-limit", type=int, default=32768)
    p.add_argument("--output", type=Path, required=True)
    p.set_defaults(function=prepare)
    p = sub.add_parser(
        "run",
        help="EXPLICIT model calls to a separately provisioned service; no training",
    )
    p.add_argument("--release", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--url", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--timeout", type=float, default=180)
    p.add_argument("--resume", action="store_true")
    p.set_defaults(function=run)
    p = sub.add_parser(
        "export",
        help="offline replay/recheck; separate blind, conditioned, action-only, DPO",
    )
    p.add_argument("--release", type=Path, required=True)
    p.add_argument("--records", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.set_defaults(function=export)
    args = parser.parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
