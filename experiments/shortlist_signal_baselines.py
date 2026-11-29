"""CPU baselines on the exact frozen interaction-matched-v1 shortlists and readable C inputs."""
import argparse
from collections import Counter,defaultdict
from copy import deepcopy
import json
from pathlib import Path
import time

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from agent_simulation.agents.schemas import validate_arguments
from agent_simulation.data.common import require,sha256
from agent_simulation.evaluation.customer_context import fixed_response_requests
from agent_simulation.evaluation.customer_readable import validate_sources
from agent_simulation.evaluation.evidence_assessment import visible_input,history_index,scene_gate
from agent_simulation.evaluation.signal_baselines import (
    CUSTOMER_FEATURES,CUSTOMER_RANK_FEATURES,SHORTLIST_BIAS_GRID,customer_features,
    shortlist_predictions,calibrate_shortlist,request_counts,action_metrics)
from agent_simulation.inference.requests import load_tokenizer
from experiments.signal_baselines import SEED,read,save,dump_rows,ranked_metrics

PARAMETERS={"max_iter":80,"max_leaf_nodes":15,"min_samples_leaf":40,
            "learning_rate":.1,"l2_regularization":1.,"early_stopping":False,"random_state":SEED}
OBJECTIVES=("exact_match","pooled_action_micro_f1")


def split_fit_parents(parents):
    """Chronological inner calibration, keeping every sibling list in one partition."""
    times=sorted({r["request"]["response_input"]["history_cutoff_exclusive"] for r in parents})
    require(len(times)>1,"Insufficient fit decision times")
    boundary=times[min(len(times)-1,max(1,int(len(times)*.8)))]
    return {r["request"]["session_id"]:("fit" if r["request"]["response_input"]["history_cutoff_exclusive"]<boundary
                                      else "calibration") for r in parents}


def behavior(target):
    a,b=bool(target["clicked_item_ids"]),bool(target["purchased_item_ids"])
    return "click_purchase" if a and b else "click_only" if a else "purchase_only" if b else "no_action"


def prepare(args):
    root=args.output
    parents={}
    for part in ("fit","dev"):
        source=args.scenes/part
        manifest=json.loads((source/"manifest.json").read_text())
        require(manifest["candidate_protocol_version"]=="interaction-matched-v1" and
                manifest["partition"]==part and manifest["split"]=="train","Wrong shortlist release")
        require(manifest["scenes_sha256"]==sha256(source/"scenes.jsonl"),"Frozen scene identity differs")
        parents[part]=read(source/"scenes.jsonl")
    membership=split_fit_parents(parents["fit"])
    require(not(set(membership)&{r["request"]["session_id"] for r in parents["dev"]}),"Fit/dev parent overlap")
    frozen={r["scene_id"]:r for r in read(args.reference) if r["role"]=="customer"}
    require(len(frozen)==48,"Expected the same 48 frozen Customer teacher scenes")
    rows=[];requests=[];features=[];labels=[];ids=[];offsets=[0];references=[]
    tokenizer=load_tokenizer("models/Qwen3-32B",local_files_only=True)
    started=time.monotonic()
    for source_part in ("fit","dev"):
        for parent in parents[source_part]:
            require(parent["partition"]==source_part,"Parent partition mismatch")
            parent_id=parent["request"]["session_id"]
            for child in parent["response_scenes"]:
                raw=child["request"];target=raw["response_target"];sid=child["candidate"]["scene_id"]
                inp=raw["response_input"]
                require(raw["assigned_split"]=="train" and raw["session_id"]==parent_id,"Source identity mismatch")
                context,prompts=fixed_response_requests(inp,history_token_budget=2048,tokenizer=tokenizer,
                    response_context_protocol="readable-v1",readable_stage="C",readable_history_policy="budgeted")
                validate_sources(context)
                request=prompts["ekb"];view=visible_input(request)
                candidate_ids=[p["item_id"] for p in view["candidate_context"]]
                require(candidate_ids==child["candidate"]["candidate_item_ids"]==
                        [p["item_id"] for p in inp["displayed_items"]],"Candidate membership/order differs")
                positive=set(target["clicked_item_ids"]+target["purchased_item_ids"])
                require(len(positive)<=1 and positive<=set(candidate_ids),"Not a single-positive shortlist")
                validate_arguments(target,request["final_schema"]["properties"]["action"])
                if sid in frozen:
                    reference=frozen[sid]
                    require(view==visible_input(reference["student_request"]),"Actual teacher visible input differs: "+sid)
                    require(target==reference["target"] and candidate_ids==reference["candidate_item_ids"],
                            "Actual teacher target/list differs")
                    references.append(sid)
                index=history_index(view);negative=set(candidate_ids)-positive
                interacted={i for i,h in index.items() if h["click"] or h["purchase"]}
                meta={"scene_id":sid,"parent_id":parent_id,"actor_id":inp["profile"]["user_id"],
                    "partition":membership[parent_id] if source_part=="fit" else "audit",
                    "original_partition":source_part,"cutoff":inp["history_cutoff_exclusive"],
                    "behavior":behavior(target),"candidate_count":len(candidate_ids),
                    "gate":scene_gate(view,target,"customer")["status"],
                    "has_interacted_distractor":bool(negative&interacted),
                    "positive_has_history":bool(positive&interacted),
                    "history_tokens":context["readable_history_tokens"]}
                x=customer_features(view)
                # All features consume the actual visible view only; no raw history or labels.
                features.append(x)
                labels.append(np.asarray([[i in target["clicked_item_ids"],i in target["purchased_item_ids"]]
                                          for i in candidate_ids],dtype=bool))
                ids.extend(candidate_ids);offsets.append(offsets[-1]+len(candidate_ids))
                rows.append(meta)
                requests.append({"scene_id":sid,"target":target,"request":request,"view":view})
                if len(rows)%50==0:
                    print(json.dumps({"phase":"shortlist_context","processed":len(rows),
                                      "seconds":time.monotonic()-started}),flush=True)
    require(set(references)==set(frozen),"Missing original 48 teacher scenes")
    require(len(rows)==397 and len({r["scene_id"] for r in rows})==397,"Incomplete shortlist cohort")
    for a,b in (("fit","calibration"),("calibration","audit")):
        require(max(r["cutoff"] for r in rows if r["partition"]==a)<
                min(r["cutoff"] for r in rows if r["partition"]==b),"Temporal split leakage")
    require(all(r["history_tokens"]<=2048 for r in rows),"History budget mismatch")
    dump_rows(root/"contexts.jsonl",requests);dump_rows(root/"scenes.jsonl",rows)
    save(root/"context-verification.json",{"candidate_order_target_and_schema_preserved":True,
        "all_sources_checked":True,"history_budget":2048,"all_history_within_budget":True,
        "same_teacher_scenes":len(references),"same_teacher_scene_ids":references,
        "all_48_teacher_visible_inputs_exactly_equal":True,"feature_names":list(CUSTOMER_FEATURES),
        "feature_scope":"Actual readable C visible view only, no raw outside history or labels.",
        "unit":"frozen single-positive child; sibling parents are kept in one temporal partition"})
    return np.concatenate(features),np.concatenate(labels),np.asarray(offsets),np.asarray(ids),rows,requests


def grouped_intervals(left,right,groups):
    """Cluster bootstrap parents, retaining child weighting for both exact match and F1."""
    indices=defaultdict(list)
    for i,g in enumerate(groups):indices[g].append(i)
    def aggregate(counts):
        result=[]
        for ix in indices.values():
            c=counts[ix];tp,fp,fn=c.sum(axis=(0,2))
            correct=sum(c[:,1:,:].sum(axis=(1,2))==0)
            result.append([tp,fp,fn,correct,len(ix)])
        return np.asarray(result)
    a,b=aggregate(left),aggregate(right)
    def metrics(v):
        tp,fp,fn,correct,total=v.sum(axis=0)
        return np.asarray([correct/total,2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.])
    rng=np.random.default_rng(SEED);deltas=[]
    for _ in range(1000):
        sample=rng.integers(0,len(a),len(a))
        deltas.append(metrics(a[sample])-metrics(b[sample]))
    delta=metrics(a)-metrics(b);quantiles=np.quantile(deltas,[.025,.975],axis=0)
    return {key:{"delta":float(delta[i]),"ci95":quantiles[:,i].tolist()}
            for i,key in enumerate(("exact_match","pooled_action_micro_f1"))} | {
            "unit":"parent_request","clusters":len(a),"repeats":1000}


def fit_and_report(data,root):
    x,y,offsets,ids,meta,requests=data
    parts=np.asarray([r["partition"] for r in meta])
    cp=np.repeat(parts,np.diff(offsets));fit=cp=="fit";audit=parts=="audit"
    cal=np.flatnonzero(parts=="calibration")
    cal_indices=np.concatenate([np.arange(offsets[i],offsets[i+1]) for i in cal])
    cal_offsets=np.r_[0,np.cumsum(np.diff(offsets)[cal])]
    # Rule scores retain their order, mapped away from 0/1 for the fixed logit-bias grid.
    scores={"always_no_action":np.zeros((len(x),2)),
        "position":np.repeat((.05+.9/(x[:,0]+1))[:,None],2,axis=1),
        "query_bigram_jaccard":np.repeat((.05+.9*x[:,4])[:,None],2,axis=1)}
    weights=np.repeat(1/np.diff(offsets),np.diff(offsets))[fit];weights=weights/weights.mean()
    for name,n in (("gbdt_rank_only",len(CUSTOMER_RANK_FEATURES)),("gbdt_with_history",len(CUSTOMER_FEATURES))):
        values=[]
        for h in range(2):
            model=HistGradientBoostingClassifier(**PARAMETERS).fit(x[fit,:n],y[fit,h],sample_weight=weights)
            require(set(model.classes_)=={False,True},"Insufficient fit head classes")
            values.append(model.predict_proba(x[:,:n])[:,list(model.classes_).index(True)])
        scores[name]=np.column_stack(values)
    results={};predictions=[];all_counts={}
    for objective in OBJECTIVES:
        results[objective]={}
        for name,score in scores.items():
            selection=({"bias":[0.,0.],"objective":"always_no_action"} if name=="always_no_action" else
                calibrate_shortlist(score[cal_indices],y[cal_indices],cal_offsets,objective=objective))
            prediction=shortlist_predictions(score,offsets,selection["bias"])
            counts=request_counts(y,prediction,offsets);all_counts[(objective,name)]=counts
            metrics={part:action_metrics(counts[parts==part]) for part in ("fit","calibration","audit")}
            metrics["audit_by_behavior"]={b:action_metrics(counts[audit&np.asarray([r["behavior"]==b for r in meta])])
                for b in sorted({r["behavior"] for r in meta}) if any(audit&np.asarray([r["behavior"]==b for r in meta]))}
            for field in ("has_interacted_distractor","positive_has_history"):
                metrics["audit_by_"+field]={str(flag):action_metrics(counts[
                    audit&np.asarray([r[field]==flag for r in meta])]) for flag in (False,True)
                    if any(audit&np.asarray([r[field]==flag for r in meta]))}
            metrics["audit_ranking"]=None if name=="always_no_action" else ranked_metrics(score,y,offsets,audit)
            results[objective][name]={"calibration":selection,"metrics":metrics}
            for i in np.flatnonzero(audit):
                a,b=offsets[i:i+2]
                action={"clicked_item_ids":ids[a:b][prediction[a:b,0]].tolist(),
                        "purchased_item_ids":ids[a:b][prediction[a:b,1]].tolist()}
                validate_arguments(action,requests[i]["request"]["final_schema"]["properties"]["action"])
                predictions.append({"scene_id":meta[i]["scene_id"],"parent_id":meta[i]["parent_id"],
                    "objective":objective,"model":name,"action":action,"target":requests[i]["target"]})
    intervals={objective:{name:grouped_intervals(all_counts[(objective,"gbdt_with_history")][audit],
        all_counts[(objective,name)][audit],[r["parent_id"] for r in meta if r["partition"]=="audit"])
        for name in ("always_no_action","position","query_bigram_jaccard","gbdt_rank_only")} for objective in OBJECTIVES}
    dump_rows(root/"audit-predictions.jsonl",predictions)
    np.savez_compressed(root/"features.npz",x=x,y=y,offsets=offsets,item_ids=ids)
    np.savez_compressed(root/"scores.npz",**scores)
    membership={part:{"scenes":sum(r["partition"]==part for r in meta),
        "parents":len({r["parent_id"] for r in meta if r["partition"]==part}),
        "behaviors":dict(Counter(r["behavior"] for r in meta if r["partition"]==part)),
        "candidates":sum(r["candidate_count"] for r in meta if r["partition"]==part)}
        for part in ("fit","calibration","audit")}
    return {"protocol":"shortlist-signal-baseline-v1","membership":membership,"results":results,
        "history_gbdt_paired_deltas":intervals,"gbdt_parameters":PARAMETERS,
        "primary_objective":"exact_match","secondary_objective":"pooled_action_micro_f1",
        "calibration_grid":list(SHORTLIST_BIAS_GRID),"all_predictions_pass_actual_action_schema":True,
        "feature_scope":"13 numeric/lexical features from actual visible view; not all prices/profile/full-text semantics.",
        "limitations":["Frozen dev has only 48 scenes / 34 parents; wide sampling uncertainty.",
         "Original 48 teacher diagnostics are fit scenes: context matching, not independent held-out performance.",
         "Synthetic lists are outcome-conditioned; conclusions do not cover full exposures or the entire Train population."]}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scenes",type=Path,default=Path("tmp/interaction-matched-audit-20261128-release"))
    p.add_argument("--reference",type=Path,default=Path("tmp/evidence-assessment-diagnostic-20261129/cases.jsonl"))
    p.add_argument("--output",type=Path,required=True);args=p.parse_args()
    require(not args.output.exists(),"Use a new dated output directory")
    args.output.mkdir(parents=True)
    files=[Path(__file__),Path("agent_simulation/evaluation/signal_baselines.py"),args.reference]
    files += [args.scenes/part/name for part in ("fit","dev") for name in ("manifest.json","scenes.jsonl")]
    save(args.output/"settings.json",{"source_sha256":{str(f):sha256(f) for f in files},
        "gbdt_parameters":PARAMETERS,"bias_grid":list(SHORTLIST_BIAS_GRID),
        "objectives":list(OBJECTIVES),"inner_calibration":"last 20% distinct fit parent decision times",
        "llm_calls":0,"gpu_used":False,"llm_training":False,"cpu_baseline_fitting":True})
    started=time.monotonic()
    report=fit_and_report(prepare(args),args.output)
    report.update(seconds=time.monotonic()-started,llm_calls=0,gpu_used=False,llm_training=False)
    save(args.output/"report.json",report)
    save(args.output/"completed.json",{"scenes":397,"report_sha256":sha256(args.output/"report.json"),"llm_calls":0})
    print(json.dumps({"completed":397,"seconds":report["seconds"],"membership":report["membership"]}),flush=True)

if __name__=="__main__":main()
