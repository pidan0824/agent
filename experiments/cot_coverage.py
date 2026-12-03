"""Extend CoT coverage with real fit decisions and labelled synthetic Query controls."""
import argparse
from collections import Counter
from contextlib import closing
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

from agent_simulation.data.catalog import Catalog
from agent_simulation.data.common import require, sha256, canonical_digest
from agent_simulation.data.releases import read_rows, write_rows, write_json, published_directory
from agent_simulation.datasets.population_sampling import prepare_population, load_sampling
from agent_simulation.datasets.selection_policy import load_policy
from agent_simulation.datasets.customer_scenes import prepare_scenes
from agent_simulation.datasets.customer_candidate_sampling import MIXED_SHORTLIST
from agent_simulation.datasets.runtime_query_scenes import runtime_query_cases
from agent_simulation.evaluation.shared_context import bind_case
from agent_simulation.evaluation.star_requests import load_release
from agent_simulation.inference.requests import load_tokenizer
from experiments.shared_context import customer_parent_cases, seller_parent_case, write_context_release


def scene_of(row):
    if row["stage"] == "seller":
        if "target_price_raw" in row:
            return row["scene"]
        item = row["target"]["prices"][0]
        old = row["previous_prices"][str(item["item_id"])]
        return "keep" if item["price_raw"] == old else "up" if item["price_raw"] > old else "down"
    if row["stage"] == "query":
        return "search"
    action = row.get("source_response_target", row.get("target", row))
    clicks, buys = action["clicked_item_ids"], action["purchased_item_ids"]
    return ("multi_item" if len(set(clicks) | set(buys)) > 1 else
            "click_purchase" if clicks and buys else "purchase_only" if buys else
            "click_only" if clicks else "no_action")


def refreshed_case(case):
    fields = {k: deepcopy(v) for k, v in case.items()
              if k not in ("direct_request", "student_request", "conditioned_appendix")}
    fields.update(supervision_source="observed_log", scenario=case["stage"] + ":" + scene_of(case))
    return bind_case(fields, case["direct_request"])


def prepare(args):
    config = json.loads(args.config.read_text())
    require(not args.output.exists(), "Use a new coverage output")
    work = args.output.with_name(args.output.name + ".work")
    require(not work.exists(), "Preparation work already exists; inspect it before starting a new release")
    work.mkdir(parents=True)
    excluded_releases = [config["base_release"], *config["exclude_releases"]]
    excluded_cases = [c for directory in excluded_releases
                      for c in read_rows(Path(directory) / "cases.jsonl")]
    excluded = {(c["stage"], str(c["source_request_id"])) for c in excluded_cases}
    excluded_counts = Counter((c["stage"], scene_of(c)) for c in excluded_cases)
    policy = load_policy()
    policy["seed"] = config["seed"]
    for stage, quotas in config["additional_scenes"].items():
        for scene, number in quotas.items():
            require(type(number) is int and number > 0, "Scene counts must be positive integers")
            policy["scene_minimum"][stage][scene] = number + excluded_counts[stage, scene]
        policy["fit_budget"][stage] = max(policy["fit_budget"][stage], sum(policy["scene_minimum"][stage].values()))
    write_json(work / "parent-policy.json", policy)
    parents = work / "parents"
    prepare_population(SimpleNamespace(config=work / "parent-policy.json", dataset=args.dataset,
                                       catalog=args.catalog, output=parents))
    groups, _ = load_sampling(parents)
    selected = []
    for stage, quotas in config["additional_scenes"].items():
        for scene, number in quotas.items():
            pool = [r for r in groups["scene-covered"]
                    if r["stage"] == stage and scene_of(r) == scene
                    and (stage, str(r["parent_id"])) not in excluded]
            pool.sort(key=lambda r: canonical_digest([config["seed"], "cot-coverage", stage, r["parent_id"]]))
            require(len(pool) >= number, f"Insufficient new fit parents: {stage}/{scene} {len(pool)}/{number}")
            selected.extend(pool[:number])
    write_rows(work / "selected-parents.jsonl", selected)
    base, _ = load_release(Path(config["base_release"]))
    cases = [refreshed_case(c) for c in base]
    tokenizer = load_tokenizer(args.tokenizer, local_files_only=True)
    from agent_simulation.agents.retrieval.bge_encoder import bge_encoder
    encoder, _ = bge_encoder("models/bge-small-zh-v1.5", device="cpu")
    source_hash = sha256(args.catalog / "manifest.json")
    with closing(Catalog(args.catalog)) as catalog:
        requests = [catalog.request(int(r["parent_id"]), all_prior=True)
                    for r in selected if r["stage"] == "response"]
        bundles, skipped = prepare_scenes(catalog, requests, encoder, seed=config["seed"],
                                         min_history=0, candidate_protocol=MIXED_SHORTLIST)
        require(not skipped, "Shortlist preparation skipped a selected parent; inspect the error")
        for bundle in bundles:
            child, = bundle["response_scenes"]
            cases.extend(customer_parent_cases(catalog, child["request"], stage="response", partition="fit",
                tokenizer=tokenizer, max_new_tokens=1024, source_hash=source_hash,
                candidate=child["candidate"], response_match_policy="purchase_compatible"))
        for row in selected:
            if row["stage"] == "seller":
                cases.append(seller_parent_case(catalog, row, source_hash))
    for case in cases:
        case.update(supervision_source="observed_log", scenario=case["stage"] + ":" + scene_of(case))
    cases.extend(runtime_query_cases(config["runtime_query_scenarios"]))
    # Apply the existing lightweight filter, with no new explanation-quality gate.
    screening = load_policy()
    screening["scene_minimum"].update(config["additional_scenes"])
    metadata = dict(protocol="shared-decision-context-v1", engine="official", seed=config["seed"],
        max_new_tokens=1024, context_limit=32768, tokenizer=args.tokenizer,
        sources={str(args.config): sha256(args.config),
                 str(parents / "manifest.json"): sha256(parents / "manifest.json"),
                 str(Path(config["base_release"]) / "manifest.json"):
                     sha256(Path(config["base_release"]) / "manifest.json")},
        sampling_policy=screening, candidate_protocol=MIXED_SHORTLIST,
        parent_budget=len(cases), training_steps=0, model_calls=0,
        scope="Existing fit decisions, additional real fit decisions, and explicitly synthetic Query controls")
    with published_directory(args.output) as out:
        report = write_context_release(out, cases, metadata, tokenizer, screening)
        retained = read_rows(out / "cases.jsonl")
        write_json(out / "coverage.json", dict(
            requested_additional=config["additional_scenes"],
            retained_by_scene=dict(Counter(c["scenario"] for c in retained)),
            retained_by_source=dict(Counter(c["supervision_source"] for c in retained)),
            base_ids=[c["case_id"] for c in base],
            excluded_releases=excluded_releases,
            new_observed_parent_overlap=len({(r["stage"], str(r["parent_id"])) for r in selected} & excluded),
            synthetic_notice="Query controls are authored simulation supervision, not observed user labels",
            context_report=report))
    print(json.dumps(report, ensure_ascii=False), flush=True)


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("--config", type=Path, default=Path("configs/cot_coverage.json"))
    p.add_argument("--dataset", type=Path, default=Path("result/lite-full-training-20261126/sft"))
    p.add_argument("--catalog", type=Path, default=Path("data/kuaisearch/lite/source/catalog"))
    p.add_argument("--tokenizer", default="models/Qwen3.5-9B")
    p.add_argument("--output", type=Path, required=True)
    prepare(p.parse_args())


if __name__ == "__main__":
    main()
