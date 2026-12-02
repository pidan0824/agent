"""Run the vendored STaR generation loop with the project's model service."""

from collections import Counter
from agent_simulation.data.releases import ROOT
from contextlib import closing
import json

from agent_simulation.data.common import require, sha256, canonical_digest
from agent_simulation.evaluation.star_official import (
    ENGINE, COMMIT, TEMPERATURE, TOP_P, RECORD_PROTOCOL, run_round, training_rows, preference_candidates,
)


def run(args):
    from agent_simulation.data.releases import new_directory, write_json
    from agent_simulation.evaluation.star_requests import load_release
    from agent_simulation.evaluation.customer_run import RowJournal, run_lock
    from agent_simulation.inference.agentic import AgenticClient
    from agent_simulation.inference.client import ModelOutputError
    from agent_simulation.inference.requests import load_tokenizer

    cases, manifest = load_release(args.release)
    cases = [c for c in cases if c["partition"] == "fit"]
    require(not set(manifest["capacity_blocked"]) & {c["case_id"] for c in cases},
            "Input capacity blocked; prepare a supported context limit")
    identity = {key: manifest[key] for key in
                ("cases_sha256", "seed", "max_new_tokens", "context_limit", "tokenizer")}
    identity.update(engine=ENGINE, upstream_commit=COMMIT, model=args.model, url=args.url,
                    temperature=TEMPERATURE, top_p=TOP_P, blind_attempts=1, fallback_attempts=1,
                    record_protocol=RECORD_PROTOCOL)
    generation = dict(backend="openai-compatible", model=args.model,
                      tokenizer=str(manifest["tokenizer"]), temperature=TEMPERATURE,
                      top_p=TOP_P, seed=manifest["seed"], max_new_tokens=manifest["max_new_tokens"],
                      run_id=canonical_digest(identity))
    if args.resume:
        out = args.output.resolve()
        require(out.is_relative_to(ROOT), "Run must stay inside project")
        require(json.loads((out / "run.json").read_text()) == identity, "Resume settings changed")
    else:
        out = new_directory(args.output, root=ROOT)
        write_json(out / "run.json", identity)
    tokenizer = load_tokenizer(manifest["tokenizer"], local_files_only=True)
    with run_lock(out), closing(RowJournal(out / "records.jsonl")) as journal, closing(AgenticClient(
        args.url, args.model, tokenizer, max_new_tokens=manifest["max_new_tokens"],
        temperature=TEMPERATURE, top_p=TOP_P, seed=manifest["seed"],
        context_limit=manifest["context_limit"], log_path=out / "model-calls.jsonl", timeout=args.timeout,
    )) as client:
        client.check_models()

        def generate(request, task_id):
            try:
                return client.complete(request, call_id=task_id), None
            except ModelOutputError as exc:
                return exc.raw_output or {"role": "assistant", "content": ""}, str(exc)

        result = run_round(cases, generate, records=journal.rows.values(), append=journal.append,
                           seed=manifest["seed"], tokenizer=tokenizer, generation=generation)
    print(json.dumps(dict(engine=ENGINE, upstream_commit=COMMIT, attempts=len(result["records"]),
                         accepted=len(result["selected"]), accuracy=result["accuracy"], response_metrics=result["response_metrics"],
                         training_steps=0), ensure_ascii=False))


def export(args):
    from agent_simulation.data.releases import read_rows, write_json, write_rows, published_directory
    from agent_simulation.evaluation.star_requests import load_release

    cases, manifest = load_release(args.release)
    cases = [c for c in cases if c["partition"] == "fit"]
    result = run_round(cases, records=read_rows(args.records), seed=manifest["seed"])
    rows = training_rows(cases, result["selected"])
    preferences = preference_candidates(cases, result)
    with published_directory(args.output, root=ROOT) as out:
        for role in ("customer", "seller"):
            role_rows = [row for row in rows if row["role"] == role]
            write_rows(out / f"{role}-sft.jsonl", role_rows)
            write_rows(out / f"{role}-dpo-candidates.jsonl", [r for r in preferences if r["role"] == role])
            for mode in ("blind", "answer_conditioned"):
                write_rows(out / f"{role}-sft_{mode}.jsonl", [r for r in role_rows if r["generation_mode"] == mode])
        write_rows(out / "decisions.jsonl", result["decisions"])
        report = dict(engine=ENGINE, upstream_commit=COMMIT, cases_sha256=manifest["cases_sha256"],
                      records_sha256=sha256(args.records), attempts=len(result["records"]), accepted=len(rows),
                      groups=dict(Counter(r["role"] + ":" + r["generation_mode"] for r in rows)),
                      accuracy=result["accuracy"], response_metrics=result["response_metrics"],
                      dpo_candidates=len(preferences),
                      preference_groups=dict(Counter(r["stage"] + ":" + r["preference_status"] for r in preferences)),
                      record_protocol=RECORD_PROTOCOL,
                      generators=list({json.dumps(r["generation"], sort_keys=True): r["generation"] for r in result["records"]}.values()),
                      training_steps=0,
                      note="Official generation loop; project JSON/action adapter. No outer fine-tuning loop executed.")
        write_json(out / "manifest.json", report)
    print(json.dumps(report, ensure_ascii=False))
