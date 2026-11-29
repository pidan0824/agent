"""Frozen blind/answer-conditioned diagnostic; explicit prepare/run/report/export commands."""
import argparse
from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import time

from agent_simulation.data.common import require, sha256
from agent_simulation.agents.schemas import strict_json, validate_arguments
from agent_simulation.evaluation.teacher_modes import (
    constrained_schema, prepare_teacher_request, leakage_hits, student_training_messages)
from agent_simulation.evaluation.customer_context import fixed_response_requests
from agent_simulation.evaluation.customer_evidence import check_evidence
from agent_simulation.evaluation.seller_quality import check_seller_evidence, seller_action_quality
from agent_simulation.inference.agentic import AgenticClient
from agent_simulation.inference.requests import load_tokenizer, prompt_tokens
from experiments.cot_sft_pilot import decision_request

SEED=20261129
def read(path):return list(map(json.loads,Path(path).read_text().splitlines()))
def write(path,value):
    with Path(path).open("x") as f:json.dump(value,f,ensure_ascii=False,indent=2);f.write("\n")
def lines(path,rows):
    with Path(path).open("x") as f:
        for row in rows:f.write(json.dumps(row,ensure_ascii=False)+"\n")
def rank(value):return hashlib.sha256((str(SEED)+value).encode()).hexdigest()
def prepare(root):
    root.mkdir(exist_ok=False,parents=True)
    old=Path("tmp/teacher-context-comparison-20261129")
    prior=json.loads((old/"frozen-manifest.json").read_text())
    pool={e["candidate"]["scene_id"]:e for b in read("tmp/interaction-matched-audit-20261128-release/fit/scenes.jsonl") for e in b["response_scenes"]}
    previous={r["scene_id"]:r for r in read(old/"cases.jsonl")}
    tok=load_tokenizer("models/Qwen3-32B",local_files_only=True)
    cases=[]
    for sid in prior["scene_ids"]:
        raw=pool[sid]["request"]
        context,requests=fixed_response_requests(raw["response_input"],history_token_budget=2048,tokenizer=tok,
            response_context_protocol="readable-v1",readable_stage="C",readable_history_policy="budgeted")
        # This entry accepts response_input; preserve the exact shortlist action mode from frozen requests.
        case={**previous[sid],"case_id":"customer:"+sid,"role":"customer","stage":"response",
            "partition":"fit","source_split":"train","context":context,"student_request":requests["ekb"]}
        require(case["candidate_item_ids"]==[p["item_id"] for p in context["candidate_context"]],"Candidate mismatch")
        cases.append(case)
    seller=[r for r in read("tmp/seller-readable-20261129/cases.jsonl") if r["partition"]=="fit"]
    for group in ("keep","up","down"):
        selected=sorted([r for r in seller if r["stratum"]==group],key=lambda r:rank(r["case_id"]))[:16]
        require(len(selected)==16,"Insufficient Seller fit stratum")
        for r in selected:
            case=deepcopy(r)
            case["student_request"]=decision_request(case,"concise")
            cases.append(case)
    require(len(cases)==96 and len({c["case_id"] for c in cases})==96,"Cohort duplicate")
    reviews={}
    for role,groups,n in (("customer",("no_action","click_only","purchase_only","both"),3),("seller",("keep","up","down"),4)):
        reviews[role]=[c["case_id"] for group in groups for c in sorted(
            [c for c in cases if c["role"]==role and c["stratum"]==group],key=lambda c:rank("review"+c["case_id"]))[:n]]
    requests=[]
    for index,c in enumerate(cases):
        c["student_request"]["final_schema"]=constrained_schema(c["student_request"]["final_schema"],c["context"])
        for mode in (("blind","answer_conditioned") if index%2==0 else ("answer_conditioned","blind")):
            request=prepare_teacher_request(c["student_request"],c["target"],role=c["role"],mode=mode)
            count=len(prompt_tokens(request["messages"],[],tok))
            require(count+768<=16384,"Capacity exceeded")
            requests.append({"case_id":c["case_id"],"generation_mode":mode,"request":request,"input_tokens":count})
    lines(root/"cases.jsonl",cases);lines(root/"requests.jsonl",requests)
    write(root/"manifest.json",{"protocol":"conditioned-comparison-v1","seed":SEED,"model":"Qwen3-32B",
        "temperature":0,"max_output_tokens":768,"concurrency":1,"context_limit":16384,
        "customer_scene_ids":prior["scene_ids"],"customer_scene_ids_sha256":prior["scene_ids_sha256"],
        "seller_fit_case_ids":[c["case_id"] for c in cases if c["role"]=="seller"],
        "review_case_ids":reviews,"cases_sha256":sha256(root/"cases.jsonl"),"requests_sha256":sha256(root/"requests.jsonl"),
        "calls":192,"training":False,"model_calls_at_freeze":0,
        "review_note":"12 per role per arm; Customer 3 per action stratum, Seller 4 per direction. Independent human review pending."})
    print("frozen",len(cases),len(requests),flush=True)

def run(root,url):
    m=json.loads((root/"manifest.json").read_text())
    require(sha256(root/"cases.jsonl")==m["cases_sha256"] and sha256(root/"requests.jsonl")==m["requests_sha256"],"Frozen input changed")
    cases={r["case_id"]:r for r in read(root/"cases.jsonl")}
    require(not (root/"outputs.jsonl").exists(),"Never overwrite attempts")
    (root/"calls").mkdir(exist_ok=False)
    tok=load_tokenizer("models/Qwen3-32B",local_files_only=True)
    for n,r in enumerate(read(root/"requests.jsonl"),1):
        c=cases[r["case_id"]];mode=r["generation_mode"];req=r["request"]
        t={"role":c["role"],"stage":c["stage"],"source_split":"train","partition":"fit",
           "generation_mode":mode,"student_request":c["student_request"],"student_messages":c["student_request"]["messages"],
           "messages":req["messages"],"evidence_context":c["context"],"target":c["target"],"status":"invalid",
           "generation_contract":"readable-enum-v1","tools":[]}
        if c["role"]=="customer":
            t.update(context_protocol="readable-v1",response_style="ekb",rationale_schema="ekb-compact-v1",
                candidate_item_ids=c["candidate_item_ids"],actor_id=c["context"]["evidence_actor_id"])
        else:t.update(seller_view_version=c["context"]["seller_view_version"],rationale_schema="seller-cited-v1")
        if req.get("rationale_protocol") == "evidence-assessment-v1":
            t.update(rationale_protocol=req["rationale_protocol"],rationale_schema=req["rationale_protocol"],
                     scene_gate=c["scene_gate"])
        out={"case_id":c["case_id"],"role":c["role"],"stratum":c["stratum"],"generation_mode":mode,
             "target":c["target"],"trajectory":t,"status":"invalid","call_index":n}
        start=time.monotonic()
        client=AgenticClient(url,m["model"],tok,temperature=0,seed=SEED,max_new_tokens=m["max_output_tokens"],
            context_limit=m["context_limit"],timeout=300,stream=True,log_path=root/"calls"/f"{n:03d}.jsonl")
        try:
            reply=client.complete(req,call_id=c["case_id"]+":"+mode)
            t["messages"]=deepcopy(req["messages"])+[reply]
            value=strict_json(reply["content"]);validate_arguments(value,req["final_schema"])
            t.update(status="ok",rationale=value["rationale"],final_action=value["action"])
            evidence=(check_evidence(t) if c["role"]=="customer" else check_seller_evidence(t))
            hits=leakage_hits(value["rationale"]);exact=value["action"]==c["target"]
            out.update(status="ok",prediction=value["action"],exact_action=exact,evidence=evidence,leakage_hits=hits)
            out["eligible_for_semantic_review"]=exact and evidence["accepted"] and not hits
            if t.get("rationale_protocol") == "evidence-assessment-v1":
                from agent_simulation.evaluation.evidence_assessment import check_assessment
                out["assessment"]=check_assessment(t)
                out["scene_gate"]=c["scene_gate"]
                out["diagnostic_mechanical_pass"]=evidence["accepted"] and out["assessment"]["accepted"]
                out["eligible_for_semantic_review"] &= out["assessment"]["accepted"] and c["scene_gate"]["status"]=="explainable"
            if out["eligible_for_semantic_review"]:
                student_training_messages(t,c["target"])
            if c["role"]=="seller":out["direction_quality"]=seller_action_quality(value["action"],c["target"],c["previous_prices"])
        except Exception as e:out.update(status="invalid",eligible_for_semantic_review=False,error=f"{type(e).__name__}: {e}")
        finally:client.close()
        out["seconds"]=time.monotonic()-start
        with (root/"outputs.jsonl").open("a") as f:f.write(json.dumps(out,ensure_ascii=False)+"\n")
        print(n,c["case_id"],mode,out["status"],out.get("exact_action"),flush=True)
    write(root/"completed.json",{"calls":m["calls"],"training":False})

def report(root):
    import numpy as np
    rows=read(root/"outputs.jsonl");m=json.loads((root/"manifest.json").read_text())
    require(len(rows)==192,"Comparison incomplete")
    logs={r["call_id"]:r for p in (root/"calls").glob("*.jsonl") for r in read(p)}
    cases={c["case_id"]:c for c in read(root/"cases.jsonl")}
    result={"cohort":"frozen fit diagnostic; no population or training-effect claim","arms":{},"training":False}
    def metric(rs):
        counts={"attempts":len(rs),"valid":sum(r["status"]=="ok" and not r.get("error") for r in rs),
            "exact_action":sum(r.get("exact_action",False) for r in rs),
            "mechanical_pass":sum(r.get("evidence",{}).get("accepted",False) for r in rs),
            "leakage_scenes":sum(bool(r.get("leakage_hits")) for r in rs),
            "eligible_for_semantic_review":sum(r.get("eligible_for_semantic_review",False) and not r.get("error") for r in rs),
            "direction_matches":sum(r.get("direction_quality",{}).get("accepted",False) for r in rs) if rs and rs[0]["role"]=="seller" else None,
            "evidence_failure_reasons":dict(Counter(x for r in rs for x in r.get("evidence",{}).get("reasons",[]))),
            "invalid_errors":dict(Counter(r["error"] for r in rs if r["status"]!="ok" or r.get("error")))}
        for key in ("input_tokens","output_tokens"):
            v=[logs[r["case_id"]+":"+r["generation_mode"]][key] for r in rs]
            counts[key]={"sum":sum(v),"median":float(np.median(v)) if v else None,"max":max(v) if v else None}
        return counts
    for role in ("customer","seller"):
        result["arms"][role]={}
        for mode in ("blind","answer_conditioned"):
            rs=[r for r in rows if r["role"]==role and r["generation_mode"]==mode]
            result["arms"][role][mode]={"all":metric(rs),"strata":{s:metric([r for r in rs if r["stratum"]==s]) for s in sorted({r["stratum"] for r in rs})}}
            result["arms"][role][mode]["seconds"]=sum(r["seconds"] for r in rs)
            if role=="customer":
                group=result["arms"][role][mode]
                group["positive_event_interaction"]={str(flag):metric([r for r in rs if r["stratum"]!="no_action" and cases[r["case_id"]]["positive_has_event_interaction"]==flag]) for flag in (True,False)}
                distractors=[r for r in rs if cases[r["case_id"]]["has_interacted_distractor"]]
                group["interacted_distractor_scenes"]={
                    "scenes":len(distractors),
                    "selected_interacted_distractor":sum(bool(
                        set(r.get("prediction",{}).get("clicked_item_ids",[])+r.get("prediction",{}).get("purchased_item_ids",[])) &
                        set(cases[r["case_id"]]["interacted_distractor_ids"])) for r in distractors)}
            from agent_simulation.evaluation.trajectories import digest
            queue=[]
            for r in rs:
                q={**r,"messages_sha256":digest(r["trajectory"]["messages"]),"selected_for_human_review":r["case_id"] in m["review_case_ids"][role],
                   "independent_human_review":"pending","labels":{k:None for k in
                       ("candidate_specific_difference","only_category_match","factual_error","price_comparison_compliant","invented_difference")},
                   "raw_output":logs[r["case_id"]+":"+mode].get("raw_output")}
                queue.append(q)
            lines(root/f"review-{role}-{mode}.jsonl",queue)
    result["scope"]="Eligibility is only exact action + mechanical evidence + leakage check, not certified CoT quality. Conditioned exactness is not blind prediction accuracy."
    write(root/"report.json",result);print(json.dumps(result,ensure_ascii=False))

def export_reviewed(root,output,reviews_path,role,mode):
    """Explicit single-role, single-mode export. Independent reviews bind full teacher messages."""
    require(not output.exists(),"Use new export directory")
    from agent_simulation.evaluation.trajectories import digest
    reviews={r["case_id"]:r for r in read(reviews_path)}
    cases={r["case_id"]:r for r in read(root/"cases.jsonl")}
    rows=[r for r in read(root/"outputs.jsonl") if r["role"]==role and r["generation_mode"]==mode]
    kept=[];decisions=[]
    for r in rows:
        review=reviews.get(r["case_id"]);t=r["trajectory"];reason=[]
        require(t.get("source_split")=="train" and t.get("partition")=="fit","Export fit Train trajectories only")
        eligible=r.get("eligible_for_semantic_review")
        if t.get("rationale_protocol")=="evidence-assessment-v1":
            from agent_simulation.evaluation.evidence_assessment import check_assessment, scene_gate, visible_input
            e=check_evidence(t) if role=="customer" else check_seller_evidence(t)
            eligible=(t.get("status")=="ok" and t["final_action"]==r["target"] and e["accepted"]
                and check_assessment(t)["accepted"] and not leakage_hits(t["rationale"])
                and scene_gate(visible_input(t["student_request"]),r["target"],role)["status"]=="explainable")
        if not eligible or r.get("error"):reason.append("failed_mechanical_action_or_leakage")
        if not review or review.get("verdict")!="pass":reason.append("semantic_review_not_passed")
        else:
            require(review.get("messages_sha256")==digest(t["messages"]),"Review transcript mismatch")
            require(review.get("reviewer") and review.get("reason"),"Review needs reviewer and reason")
        if not reason:
            evidence=check_evidence(t) if role=="customer" else check_seller_evidence(t)
            require(evidence["accepted"],"Evidence replay failed")
            messages=student_training_messages(t,r["target"])
            case=cases[r["case_id"]]
            initial_id=digest([r["case_id"],t["student_request"]])
            identity={key:case[key] for key in ("actor_id","scene_id","source_request_id","dataset_manifest_sha256") if key in case}
            identity.update(initial_state_id=initial_id,trajectory_id=digest([initial_id,mode,t["messages"]]))
            kept.append({**deepcopy(t),**identity,"teacher_messages":deepcopy(t["messages"]),"messages":messages,
                "prompt":messages[:-1],"generation_mode":mode,"semantic_review":review})
        decisions.append({"case_id":r["case_id"],"reasons":reason})
    require(kept,"No reviewed rationales; no training files exported")
    output.mkdir(parents=True)
    lines(output/"cot.jsonl",kept)
    write(output/"manifest.json",{"generation_mode":mode,"role":role,"rationale_scenes":len(kept),
        "training_started":False,"source_outputs_sha256":sha256(root/"outputs.jsonl")})
    lines(output/"decisions.jsonl",decisions)

def main():
    p=argparse.ArgumentParser();p.add_argument("command",choices=("prepare","run","report","export"))
    p.add_argument("--output",type=Path,required=True);p.add_argument("--url",default="http://127.0.0.1:18034/v1")
    p.add_argument("--reviews",type=Path);p.add_argument("--export-output",type=Path)
    p.add_argument("--role",choices=("customer","seller"));p.add_argument("--generation-mode",choices=("blind","answer_conditioned"))
    a=p.parse_args()
    if a.command=="prepare":prepare(a.output)
    elif a.command=="run":run(a.output,a.url)
    elif a.command=="report":report(a.output)
    else:
        require(a.reviews and a.export_output and a.role and a.generation_mode,"Explicit reviewed export inputs required")
        export_reviewed(a.output,a.export_output,a.reviews,a.role,a.generation_mode)
if __name__=="__main__":main()
