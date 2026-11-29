"""Completely audit a frozen Customer selection without embeddings, LLMs or training."""
import argparse
from collections import Counter, defaultdict
from contextlib import closing
import json
from pathlib import Path
import time

from agent_simulation.data.catalog import Catalog
from agent_simulation.data.common import require, rows, sha256
from agent_simulation.datasets.customer_selection import read_selection
from agent_simulation.evaluation.customer_gate_audit import VERSION, audit_view, gate_request
from agent_simulation.inference.requests import load_tokenizer

BEHAVIORS=("no_action","click_only","purchase_only","click_purchase")
def behavior(target):
    return ("click_purchase" if target["clicked_item_ids"] and target["purchased_item_ids"] else
            "click_only" if target["clicked_item_ids"] else "purchase_only" if target["purchased_item_ids"] else "no_action")

def read(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]

def write(path, value):
    with path.open("x") as f:json.dump(value,f,ensure_ascii=False,indent=2);f.write("\n")

def append(path, value):
    with path.open("a") as f:f.write(json.dumps(value,ensure_ascii=False,separators=(",",":"))+"\n")

def cache_selected_actors(catalog, selected, output):
    c=catalog.connection
    probes=[selected[0]["session_id"],max(selected,key=lambda r:r["exposure_count"])["session_id"],
            max(selected,key=lambda r:r["prior_requests"])["session_id"]]
    before={sid:catalog.request(sid,all_prior=True) for sid in set(probes)}
    database=c.execute("SELECT current_database()").fetchone()[0]
    original='"'+database.replace('"','""')+'".main.'
    users=sorted({r["actor_id"] for r in selected})
    cutoff=max(r["history_cutoff_exclusive"] for r in selected)
    c.execute(f"CREATE TEMP TABLE requests AS SELECT * FROM {original}requests WHERE split='train' AND time_index<=? AND user_id IN (SELECT unnest(?::BIGINT[]))",[cutoff,users])
    c.execute(f"CREATE TEMP TABLE ranking_observations AS SELECT o.* FROM {original}ranking_observations o SEMI JOIN requests r USING(session_id)")
    c.execute("CREATE TEMP TABLE audit_background AS SELECT * FROM customer_background WHERE source_split='train' AND time_index<? AND user_id IN (SELECT unnest(?::BIGINT[]))",[cutoff,users])
    c.execute("CREATE OR REPLACE TEMP VIEW customer_background AS SELECT * FROM audit_background")
    c.execute(f"""CREATE TEMP TABLE products AS SELECT p.* FROM {original}products p SEMI JOIN (
        SELECT unnest(impressed_item_ids) item_id FROM requests UNION
        SELECT unnest(recently_clicked_item_ids) FROM audit_background UNION
        SELECT unnest(recently_purchased_item_ids) FROM audit_background) i USING(item_id)""")
    require(all(catalog.request(sid,all_prior=True)==value for sid,value in before.items()),"Local read cache changed source facts")
    report={name:c.execute("SELECT count(*) FROM "+name).fetchone()[0] for name in ("requests","ranking_observations","products","audit_background")}
    report.update(probe_ids=sorted(before),facts_unchanged=True,scope="Process-local TEMP tables; canonical catalog is read-only")
    write(output/("cache-audit-"+str(time.time_ns())+".json"),report)
    print(json.dumps({"phase":"cached",**report}),flush=True)

def summarize(records, root, settings, elapsed):
    counts={}
    reasons={}
    signals={}
    for b in BEHAVIORS:
        rs=[r for r in records if r["behavior"]==b]
        counts[b]={"requests":len(rs),"explainable":sum(r["status"]=="explainable" for r in rs),
                   "ambiguous":sum(r["status"]=="ambiguous" for r in rs),"errors":sum(r["status"]=="error" for r in rs),
                   "partially_explainable_requests":sum(0<r.get("gate",{}).get("explainable_positive_count",0)<r.get("gate",{}).get("positive_count",0) for r in rs)}
        reasons[b]=dict(Counter(r["reason"] for r in rs))
        signals[b]=dict(Counter(k for r in rs for k in r.get("gate",{}).get("signal_kinds",[])))
    positives=[{"source_request_id":r["source_request_id"],"behavior":r["behavior"],**item}
               for r in records for item in r.get("gate",{}).get("positive_items",[])]
    with (root/"positive-items.jsonl").open("x") as f:
        for p in positives:f.write(json.dumps(p,ensure_ascii=False)+"\n")
    report={"protocol":VERSION,"scope":"All frozen selected original Train requests; full real exposure, not sampled shortlists",
        "requested":settings["selected_requests"],"processed":len(records),"counts":counts,
        "totals":{k:sum(v[k] for v in counts.values()) for k in ("requests","explainable","ambiguous","errors","partially_explainable_requests")},
        "main_reasons_by_behavior":reasons,"signal_scene_counts_by_behavior":signals,
        "positive_items":{"total":len(positives),"explainable":sum(p["status"]=="explainable" for p in positives),
                          "ambiguous":sum(p["status"]=="ambiguous" for p in positives)},
        "exposure_items":sum(r.get("exposure_count",0) for r in records),
        "seconds":elapsed,"model_calls":0,"embedding_calls":0,"training":False,
        "source_settings":settings,
        "caveats":["Signal contrasts may oppose the target; gate passage is not certified rationale quality.",
          "No-action candidate contrasts do not establish why nothing was clicked.",
          "Other observed positives never act as distractors. Parent passage requires every observed positive to pass.",
          "All original exposures are kept. Future synthetic shortlists must rerun gating on their actual visible context.",
          "History is the readable C budgeted view (2048 tokens by default); current prices are not used.",
          "Official Train membership is used in full; pilot fit/dev/audit time bands are metadata only, not new train releases."]}
    require(len(records)==settings["selected_requests"],"Incomplete selected-request audit")
    write(root/"report.json",report)
    labels={"no_action":"无动作","click_only":"仅点击","purchase_only":"仅购买","click_purchase":"点击且购买"}
    text=["# 6313条请求的完整离线门控","",report["scope"],"",
          "| 行为 | 原请求 | 有信号 | 证据不足 | 处理错误 | 部分正例有信号 |",
          "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for b,rs in counts.items():
        text.append("| "+labels[b]+" | "+" | ".join(str(rs[k]) for k in
                    ("requests","explainable","ambiguous","errors","partially_explainable_requests"))+" |")
    text+=["","## 原因（互斥主原因）",""]
    for b in BEHAVIORS:text.append(labels[b]+": "+json.dumps(reasons[b],ensure_ascii=False))
    text+=["","## 信号（可重叠）",""]
    for b in BEHAVIORS:text.append(labels[b]+": "+json.dumps(signals[b],ensure_ascii=False))
    text+=["","## 口径",""]+["- "+x for x in report["caveats"]]
    (root/"report.md").open("x").write("\n".join(text)+"\n")
    write(root/"completed.json",{"requests":len(records),"errors":report["totals"]["errors"],
        "gates_sha256":sha256(root/"gates.jsonl"),"model_calls":0,"training":False})
    print(json.dumps(report,ensure_ascii=False),flush=True)
    return report

def run(args):
    start=time.monotonic()
    ids,selection=read_selection(args.selection,dataset=args.dataset,split="train")
    require(len(ids)==6313,"Expected the frozen 6313-request selection")
    require(not args.output.exists() or args.resume,"Use new output or explicit resume")
    args.output.mkdir(parents=True,exist_ok=args.resume)
    release=json.loads((args.dataset/"manifest.json").read_text())
    settings={"protocol":VERSION,"selection":str(args.selection),"dataset":str(args.dataset),
        "selection_manifest_sha256":sha256(args.selection/"manifest.json"),"selected_sha256":sha256(args.selection/"selected.parquet"),
        "dataset_manifest_sha256":sha256(args.dataset/"manifest.json"),
        "catalog_manifest_sha256":release["catalog_manifest_sha256"],"selected_requests":len(ids),
        "history_token_budget":args.history_budget,"history_limit":10,"source_split":"train",
        "source_sha256":{str(p):sha256(p) for p in (Path(__file__),Path("agent_simulation/evaluation/customer_gate_audit.py"),
             Path("agent_simulation/evaluation/evidence_assessment.py"),Path("agent_simulation/evaluation/customer_readable.py"),
             Path("agent_simulation/evaluation/customer_context.py"))},
        "tokenizer":str(args.tokenizer),"model_calls":0,"embedding_calls":0,"training":False,
        "original_exposure_candidates_preserved":True}
    config=args.output/"settings.json"
    if config.exists():require(json.loads(config.read_text())==settings,"Resume inputs/code changed")
    else:write(config,settings);write(args.output/"selected-ids.json",ids)
    prior=read(args.output/"gates.jsonl") if (args.output/"gates.jsonl").exists() else []
    seen={r["source_request_id"] for r in prior}
    require(len(prior)==len(seen) and seen<=set(ids),"Duplicate or foreign processed IDs")
    if (args.output/"completed.json").exists():
        require(seen==set(ids),"Completed audit membership differs")
        print((args.output/"report.json").read_text());return
    tok=load_tokenizer(args.tokenizer,local_files_only=True)
    with closing(Catalog(release["catalog"])) as catalog:
        require(sha256(catalog.directory/"manifest.json")==release["catalog_manifest_sha256"],"Catalog identity changed")
        c=catalog.connection;c.execute("SET threads=2");c.execute("SET memory_limit='4GB'")
        c.execute("SET temp_directory=?",[str(args.output/"spill")])
        selected=rows(c,"SELECT * FROM read_parquet(?) ORDER BY session_id",[str(args.selection/"selected.parquet")])
        require([r["session_id"] for r in selected]==ids,"Selection order/membership differs")
        cache_selected_actors(catalog,selected,args.output)
        for item in selected:
            sid=item["session_id"]
            if sid in seen:continue
            row={"source_request_id":sid,"actor_id":item["actor_id"],"selection_stratum":item["stratum"],
                 "behavior":item["behavior"],"exposure_count":item["exposure_count"],"source_split":"train"}
            try:
                raw=catalog.request(sid,all_prior=True)
                require(raw["assigned_split"]=="train","Non-Train request")
                inp=raw["response_input"];target=raw["response_target"]
                require(inp["history_cutoff_exclusive"]==item["history_cutoff_exclusive"] and
                        inp["profile"]["user_id"]==item["actor_id"],"Source identity/cutoff mismatch")
                require(behavior(target)==row["behavior"],"Frozen behavior mismatch")
                view,context_audit=audit_view(inp,tok,history_budget=args.history_budget)
                require(len(view["candidate_context"])==row["exposure_count"],"Candidate set changed")
                gate=gate_request(view,target)
                row.update(status=gate["status"],reason=gate["reason"],gate=gate,context_audit=context_audit,
                           target=target,query=inp["query"])
            except Exception as exc:
                row.update(status="error",reason="source_or_processing_error",error=f"{type(exc).__name__}: {exc}")
                append(args.output/"errors.jsonl",row)
            append(args.output/"gates.jsonl",row);prior.append(row);seen.add(sid)
            if len(seen)%50==0 or len(seen)==len(ids):
                progress={"processed":len(seen),"total":len(ids),"seconds":time.monotonic()-start,
                          "statuses":dict(Counter(r["status"] for r in prior))}
                append(args.output/"progress.jsonl",progress);print(json.dumps(progress),flush=True)
    require(seen==set(ids),"Missing selected requests")
    if not (args.output/"errors.jsonl").exists():(args.output/"errors.jsonl").open("x").close()
    summarize(prior,args.output,settings,time.monotonic()-start)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--selection",type=Path,default=Path("result/lite-full-training-20261126/customer-scenes-evidence-100"))
    p.add_argument("--dataset",type=Path,default=Path("result/lite-full-training-20261126/sft"))
    p.add_argument("--output",type=Path,required=True);p.add_argument("--history-budget",type=int,default=2048)
    p.add_argument("--tokenizer",type=Path,default=Path("models/Qwen3-32B"));p.add_argument("--resume",action="store_true")
    run(p.parse_args())
if __name__=="__main__":main()
