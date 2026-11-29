"""Offline gate/replay audit and opt-in assessment diagnostic preparation/reporting."""
import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import json
from pathlib import Path

from agent_simulation.data.common import require, sha256
from agent_simulation.evaluation.evidence_assessment import (
    VERSION, assessment_student_request, visible_input, scene_gate, check_assessment)
from agent_simulation.evaluation.teacher_modes import prepare_teacher_request
from agent_simulation.evaluation.customer_quality import behavior_stratum
from agent_simulation.evaluation.customer_context import fixed_response_requests
from agent_simulation.inference.requests import load_tokenizer, prompt_tokens
from experiments.answer_conditioned import read, write, lines, rank

SOURCE = Path("tmp/answer-conditioned-20261129")
REVIEWS = Path("tmp/answer-conditioned-review-20261129/reviews.jsonl")


def counts(rows):
    result = {}
    for role in sorted({r["role"] for r in rows}):
        rs = [r for r in rows if r["role"]==role]
        result[role] = {"total":len(rs), "gates":dict(Counter(r["gate"]["status"] for r in rs)),
                        "strata":{s:dict(Counter(r["gate"]["status"] for r in rs if r["stratum"]==s))
                                  for s in sorted({r["stratum"] for r in rs})}}
    return result


def audit(root):
    root.mkdir(exist_ok=False, parents=True)
    tok=load_tokenizer("models/Qwen3-32B",local_files_only=True)
    gate_rows=[]
    fit_source=Path("tmp/interaction-matched-audit-20261128-release/fit/scenes.jsonl")
    for parent in read(fit_source):
        require(parent["partition"]=="fit","Fit gate audit only")
        for child in parent["response_scenes"]:
            raw=child["request"]
            context,requests=fixed_response_requests(raw["response_input"],history_token_budget=2048,tokenizer=tok,
                response_context_protocol="readable-v1",readable_stage="C",readable_history_policy="budgeted")
            target=raw["response_target"]
            case_id="customer:"+child["candidate"]["scene_id"]
            gate_rows.append({"case_id":case_id,"role":"customer","stratum":behavior_stratum(target),
                              "gate":scene_gate(visible_input(requests["ekb"]),target,"customer")})
    from experiments.cot_sft_pilot import decision_request
    seller_source=Path("tmp/seller-readable-20261129/cases.jsonl")
    for case in read(seller_source):
        if case["partition"]!="fit":continue
        gate_rows.append({"case_id":case["case_id"],"role":"seller","stratum":case["stratum"],
            "gate":scene_gate(visible_input(decision_request(case,"concise")),case["target"],"seller")})
    lines(root/"fit-gates.jsonl",gate_rows)
    cases={c["case_id"]:c for c in read(SOURCE/"cases.jsonl")}
    reviews={r["case_id"]:r for r in read(REVIEWS)}
    details=[]
    for row in read(SOURCE/"outputs.jsonl"):
        if row["generation_mode"]!="answer_conditioned":continue
        t=row["trajectory"];c=cases[row["case_id"]]
        gate=scene_gate(visible_input(t["student_request"]),c["target"],c["role"])
        check=check_assessment(t,replay=True)
        review=reviews.get(row["case_id"])
        details.append({"case_id":row["case_id"],"role":c["role"],"stratum":c["stratum"],"gate":gate,
            "check":check,"assistant_review":review,
            "gate_matches_grounded_core": (gate["status"]=="explainable") == (review["assistant_decision"]=="grounded_core") if review else None})
    require(len(details)==96,"Expected 96 saved conditioned outputs")
    lines(root/"replay.jsonl",details)
    reviewed=[r for r in details if r["assistant_review"]]
    require(len(reviewed)==24,"Review source mismatch")
    report={"protocol":VERSION,"fit_gates":counts(gate_rows),"diagnostic_cohort_gates":counts(details),
        "replay":{"calls":96,"missing_claims":sum("missing_claims" in r["check"]["structural_reasons"] for r in details),
                  "semantic_pattern_scenes":sum(r["check"]["semantic_detected"] for r in details),
                  "patterns":dict(Counter(reason for r in details for reason in r["check"]["text_reasons"]+r["check"]["prose_probe_reasons"]))},
        "reviewed":{"total":24,"semantic_pattern_scenes":sum(r["check"]["semantic_detected"] for r in reviewed),
                    "grounded_core_flagged":[r["case_id"] for r in reviewed if r["assistant_review"]["assistant_decision"]=="grounded_core" and r["check"]["semantic_detected"]],
                    "problematic_detected":[r["case_id"] for r in reviewed if r["assistant_review"]["assistant_decision"]=="problematic" and r["check"]["semantic_detected"]],
                    "problematic_missed":[r["case_id"] for r in reviewed if r["assistant_review"]["assistant_decision"]=="problematic" and not r["check"]["semantic_detected"]],
                    "gate_disagreements":[{"case_id":r["case_id"],"gate":r["gate"]["status"],"review":r["assistant_review"]["assistant_decision"]}
                        for r in reviewed if not r["gate_matches_grounded_core"]]},
        "source_hashes":{str(p):sha256(p) for p in (fit_source,seller_source,SOURCE/"cases.jsonl",SOURCE/"outputs.jsonl",REVIEWS)},
        "model_calls":0,"scope":"Missing claims is version incompatibility, not detected reasoning error. Prose probes are bounded, not complete verification. A gate signal is not semantic quality or proof of target."}
    write(root/"report.json",report)
    print(json.dumps(report,ensure_ascii=False),flush=True)


def prepare(root, *, source=SOURCE, diagnostic_all=False):
    root.mkdir(exist_ok=False,parents=True)
    cases=read(source/"cases.jsonl")
    require(len(cases)==96 and all(c["partition"]=="fit" for c in cases),"Use same 96 frozen fit cases")
    tok=load_tokenizer("models/Qwen3-32B",local_files_only=True)
    requests=[];actions=[]
    for case in cases:
        base=case["student_request"]
        student=assessment_student_request(base,case["role"])
        view=visible_input(student)
        case["scene_gate"]=scene_gate(view,case["target"],case["role"])
        case["student_request"]=student
        # Keep an action-only frozen request and target for every scene, even skipped CoT.
        direct=deepcopy(base)
        direct["final_schema"]=deepcopy(base["final_schema"]["properties"]["action"])
        header=direct["messages"][0]["content"]
        header=header.split("\n解释要求",1)[0] if case["role"]=="customer" else header.split("\n输出rationale",1)[0]
        direct["messages"][0]["content"]=header+"\n只输出action动作JSON，不生成解释。"
        actions.append({"case_id":case["case_id"],"role":case["role"],"stratum":case["stratum"],
                        "target":case["target"],"request":direct,"gate":case["scene_gate"]["status"]})
        if diagnostic_all or case["scene_gate"]["status"]=="explainable":
            request=prepare_teacher_request(student,case["target"],role=case["role"],mode="answer_conditioned")
            count=len(prompt_tokens(request["messages"],[],tok))
            require(count+768<=16384,"Capacity exceeded")
            requests.append({"case_id":case["case_id"],"generation_mode":"answer_conditioned",
                             "request":request,"input_tokens":count})
    lines(root/"cases.jsonl",cases);lines(root/"requests.jsonl",requests);lines(root/"action-only-cases.jsonl",actions)
    write(root/"manifest.json",{"protocol":VERSION,"seed":20261129,"temperature":0,"model":"Qwen3-32B",
        "max_output_tokens":768,"context_limit":16384,"concurrency":1,"calls":len(requests),
        "diagnostic_all":diagnostic_all,"ambiguous_training_export":False,
        "source_cases_sha256":sha256(source/"cases.jsonl"),"cases_sha256":sha256(root/"cases.jsonl"),
        "requests_sha256":sha256(root/"requests.jsonl"),"action_cases_sha256":sha256(root/"action-only-cases.jsonl"),
        "gates":counts([{"role":c["role"],"stratum":c["stratum"],"gate":c["scene_gate"]} for c in cases]),
        "model_calls_at_freeze":0,"training":False})
    print("prepared",len(cases),"scenes",len(requests),"teacher requests",flush=True)


def report(root):
    m=json.loads((root/"manifest.json").read_text())
    outputs=read(root/"outputs.jsonl");cases={c["case_id"]:c for c in read(root/"cases.jsonl")}
    require(len(outputs)==m["calls"],"Incomplete generation")
    logs={r["call_id"]:r for p in (root/"calls").glob("*.jsonl") for r in read(p)}
    from agent_simulation.evaluation.trajectories import digest
    from agent_simulation.evaluation.customer_evidence import check_evidence
    from agent_simulation.evaluation.seller_quality import check_seller_evidence
    from agent_simulation.evaluation.teacher_modes import student_training_messages, leakage_hits
    from agent_simulation.agents.schemas import strict_json, validate_arguments
    # Do not mutate generation records. Recompute with the final protocol-aware provenance checker.
    recomputed=[]
    for raw in outputs:
        r=deepcopy(raw);t=r["trajectory"];case=cases[r["case_id"]]
        if t.get("status")=="ok" and not r.get("error"):
            final=strict_json(t["messages"][-1]["content"])
            validate_arguments(final,case["student_request"]["final_schema"])
            require(final["rationale"]==t["rationale"] and final["action"]==t["final_action"],"Original output changed")
            r["generation_time_evidence"]=r.get("evidence")
            r["evidence"]=(check_evidence if r["role"]=="customer" else check_seller_evidence)(t)
            r["assessment"]=check_assessment(t)
            r["diagnostic_mechanical_pass"]=r["evidence"]["accepted"] and r["assessment"]["accepted"]
            r["eligible_for_semantic_review"]=r["diagnostic_mechanical_pass"] and r["exact_action"] and not leakage_hits(t["rationale"]) and case["scene_gate"]["status"]=="explainable"
            if r["eligible_for_semantic_review"]:
                student_training_messages(t,case["target"])
        r["checks_recomputed"]=True
        recomputed.append(r)
    lines(root/"rechecked-outputs.jsonl",recomputed)
    write(root/"recheck-manifest.json",{"source_outputs_sha256":sha256(root/"outputs.jsonl"),
        "rechecked_outputs_sha256":sha256(root/"rechecked-outputs.jsonl"),"calls":len(recomputed),
        "protocol":VERSION,"reason":"Final source checker accepts versioned claims; no output or model-call changes."})
    outputs=recomputed
    result={"groups":{},"training":False,"independent_human_review":"pending"}
    for role in ("customer","seller"):
        result["groups"][role]={}
        for gate in ("explainable","ambiguous"):
            rows=[r for r in outputs if r["role"]==role and cases[r["case_id"]]["scene_gate"]["status"]==gate]
            def metric(rs):
                return {"attempts":len(rs),"valid":sum(r["status"]=="ok" and not r.get("error") for r in rs),
                    "exact_action":sum(r.get("exact_action",False) for r in rs),
                    "old_mechanical_pass":sum(r.get("evidence",{}).get("accepted",False) for r in rs),
                    "assessment_pass":sum(r.get("assessment",{}).get("accepted",False) for r in rs),
                    "joint_mechanical_pass":sum(r.get("diagnostic_mechanical_pass",False) for r in rs),
                    "eligible_for_semantic_review":sum(r.get("eligible_for_semantic_review",False) for r in rs),
                    "claims_rejected_scenes":sum(bool(r.get("assessment",{}).get("structural_reasons")) for r in rs),
                    "result_or_label_leak_scenes":sum(bool(set(r.get("assessment",{}).get("text_reasons",[])) &
                        {"supervision_word","action_condition","outcome_as_evidence"}) for r in rs),
                    "currency_scenes":sum("unconfirmed_currency" in r.get("assessment",{}).get("text_reasons",[]) for r in rs),
                    "long_term_scenes":sum("unsupported_long_term" in r.get("assessment",{}).get("text_reasons",[]) for r in rs),
                    "claim_reasons":dict(Counter(x for r in rs for x in r.get("assessment",{}).get("structural_reasons",[]))),
                    "text_reasons":dict(Counter(x for r in rs for x in r.get("assessment",{}).get("text_reasons",[]))),
                    "prose_probe_reasons":dict(Counter(x for r in rs for x in r.get("assessment",{}).get("prose_probe_reasons",[]))),
                    "errors":dict(Counter(r["error"] for r in rs if r.get("error"))),
                    "output_tokens":sum(logs[r["case_id"]+":answer_conditioned"]["output_tokens"] for r in rs)}
            strata=sorted({r["stratum"] for r in rows})
            selected=[]
            for index in range(12):
                candidates=[r for r in sorted(rows,key=lambda r:rank("assessment-review"+r["case_id"]))
                            if r not in selected and (not strata or r["stratum"]==strata[index%len(strata)])]
                if not candidates:
                    candidates=[r for r in sorted(rows,key=lambda r:rank("assessment-review"+r["case_id"])) if r not in selected]
                if candidates:selected.append(candidates[0])
            selected_ids={r["case_id"] for r in selected}
            queue=[]
            for row in rows:
                queue.append({**row,"raw_output":logs[row["case_id"]+":answer_conditioned"].get("raw_output"),
                    "messages_sha256":digest(row["trajectory"]["messages"]),
                    "selected_for_human_review":row["case_id"] in selected_ids,
                    "independent_human_review":"pending","labels":{key:None for key in (
                        "candidate_specific_difference","only_category_match","factual_error","price_comparison_compliant",
                        "invented_difference","honestly_admits_insufficient_information")}})
            lines(root/f"review-{role}-{gate}.jsonl",queue)
            result["groups"][role][gate]={"all":metric(rows),"strata":{s:metric([r for r in rows if r["stratum"]==s]) for s in strata},
                "review_selected":len(selected),"review_shortfall":max(0,12-len(selected)),
                "note":"Ambiguous outputs are diagnostic only; review eligibility remains zero." if gate=="ambiguous" else ""}
    result["scope"]="Mechanical/claims checks do not certify explanation quality; selection is frozen stratum round-robin without quality-based filtering."
    write(root/"report.json",result);print(json.dumps(result,ensure_ascii=False))


def main():
    p=argparse.ArgumentParser()
    p.add_argument("command",choices=("audit","prepare","report"));p.add_argument("--output",type=Path,required=True)
    p.add_argument("--source",type=Path,default=SOURCE);p.add_argument("--diagnostic-all",action="store_true")
    a=p.parse_args()
    if a.command=="audit":audit(a.output)
    elif a.command=="prepare":prepare(a.output,source=a.source,diagnostic_all=a.diagnostic_all)
    else:report(a.output)
if __name__=="__main__":main()
