"""Run fixed CPU GBDT signal diagnostics on frozen Customer/Seller inputs."""
import argparse
from collections import Counter
from contextlib import closing
import json
from pathlib import Path
import time

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, recall_score

from agent_simulation.data.catalog import Catalog
from agent_simulation.data.common import require, rows, sha256
from agent_simulation.evaluation.customer_gate_audit import feature_signatures
from agent_simulation.evaluation.seller_readable import readable_view as seller_view
from agent_simulation.evaluation.signal_baselines import (
    CUSTOMER_FEATURES, CUSTOMER_RANK_FEATURES, frozen_customer_view, customer_features,
    seller_features, temporal_partitions, threshold_on_dev, request_counts,
    action_metrics, paired_f1_interval)
from experiments.customer_selection_gate import cache_selected_actors

SEED=20261129


def read(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def save(path,value):
    with path.open("x") as f:
        json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False);f.write("\n")


def dump_rows(path,values):
    with path.open("x") as f:
        for value in values:f.write(json.dumps(value,ensure_ascii=False,allow_nan=False)+"\n")


def extract_customer(args,root):
    gate_path=args.customer_audit/"gates.jsonl"
    gates=read(gate_path)
    require(len(gates)==6313 and len({g["source_request_id"] for g in gates})==6313,"Full 6313 selection required")
    require(all(g["status"]!="error" for g in gates),"Source gate errors")
    settings=json.loads((args.customer_audit/"settings.json").read_text())
    completion=json.loads((args.customer_audit/"completed.json").read_text())
    require(completion["gates_sha256"]==sha256(gate_path),"Gate source changed")
    release=json.loads((Path(settings["dataset"])/"manifest.json").read_text())
    features=[];labels=[];ids=[];meta=[];offsets=[0]
    started=time.monotonic()
    with closing(Catalog(release["catalog"])) as catalog:
        db=catalog.connection
        db.execute("SET threads=2");db.execute("SET memory_limit='4GB'")
        db.execute("SET temp_directory=?",[str(root/"spill")])
        selected=rows(db,"SELECT * FROM read_parquet(?) ORDER BY session_id",
                      [str(Path(settings["selection"])/"selected.parquet")])
        require([r["session_id"] for r in selected]==[g["source_request_id"] for g in gates],"Selection membership changed")
        cache_selected_actors(catalog,selected,root)
        for g in gates:
            raw=catalog.request(g["source_request_id"],all_prior=True)
            inp,target=raw["response_input"],raw["response_target"]
            require(raw["assigned_split"]=="train" and target==g["target"],"Source labels/split changed")
            view=frozen_customer_view(inp,g["context_audit"])
            signatures=feature_signatures(view)
            for p in g["gate"]["positive_items"]:
                sig=signatures[p["item_id"]]
                expected=p["gate_features"]
                require(list(map(bool,sig[:4]))==[expected[k] for k in
                    ("history_click","history_purchase","history_brand_match","history_leaf_category_match")]
                    and sorted(sig[4])==expected["query_terms_present"],"Frozen visible feature mismatch")
            x=customer_features(view,inp["short_term_memory"]["search_history"])
            item_ids=[p["item_id"] for p in inp["displayed_items"]]
            require(len(x)==g["exposure_count"],"Exposure count changed")
            y=np.asarray([[i in target["clicked_item_ids"],i in target["purchased_item_ids"]]
                          for i in item_ids],dtype=bool)
            features.append(x);labels.append(y);ids.extend(item_ids)
            offsets.append(offsets[-1]+len(x))
            meta.append({"request_id":g["source_request_id"],"actor_id":g["actor_id"],
                "cutoff":g["context_audit"]["cutoff_exclusive"],"behavior":g["behavior"],
                "gate":g["status"],"candidate_count":len(x)})
            if len(meta)%250==0:
                print(json.dumps({"phase":"customer_features","processed":len(meta),"total":6313,
                                  "seconds":time.monotonic()-started}),flush=True)
    x=np.concatenate(features);y=np.concatenate(labels)
    offsets=np.asarray(offsets,dtype=np.int64);ids=np.asarray(ids,dtype=np.int64)
    partitions=temporal_partitions([r["cutoff"] for r in meta])
    for r,p in zip(meta,partitions):r["partition"]=str(p)
    require(len(x)==429610 and len(meta)==6313,"Incomplete extraction")
    dump_rows(root/"customer-requests.jsonl",meta)
    np.savez_compressed(root/"customer-features.npz",x=x,y=y,offsets=offsets,item_ids=ids)
    save(root/"customer-feature-contract.json",{
        "features":list(CUSTOMER_FEATURES),"gate_features_replayed_for_all_original_positives":True,
        "history":"Exact frozen 2048-token visible IDs; snapshot/event presence not added",
        "exclusions":["target","gate_decision","actor_id","item_id","cutoff","stratum","current_price"],
        "position_semantics":"Original impressed_item_ids array order, not verified UI rank",
        "source_gate_sha256":sha256(gate_path),"source_settings":settings,
        "feature_extraction_seconds":time.monotonic()-started})
    return x,y,offsets,ids,meta


def ranked_metrics(scores,labels,offsets,mask):
    result={}
    for h,name in enumerate(("click","purchase")):
        hits=[];ndcg=[]
        for request in np.flatnonzero(mask):
            a,b=offsets[request:request+2]
            actual=labels[a:b,h];n=int(sum(actual))
            if not n:continue
            rank=np.argsort(-scores[a:b,h],kind="stable")
            hits.append(bool(actual[rank[0]]))
            k=min(5,len(rank));discount=1/np.log2(np.arange(2,k+2))
            ideal=discount[:min(n,k)].sum()
            ndcg.append(float((actual[rank[:k]]*discount).sum()/ideal))
        result[name]={"positive_requests":len(hits),"hit_at_1":float(np.mean(hits)) if hits else None,
                      "ndcg_at_5":float(np.mean(ndcg)) if ndcg else None}
    return result


def run_customer(x,y,offsets,ids,meta,root):
    partitions=np.asarray([r["partition"] for r in meta])
    candidate_parts=np.repeat(partitions,np.diff(offsets))
    fit,dev=candidate_parts=="fit",candidate_parts=="dev"
    audit=partitions=="audit"
    weights=np.repeat(1/np.diff(offsets),np.diff(offsets))
    weights=weights[fit]/weights[fit].mean()
    scores={
        "always_no_action":np.zeros((len(x),2)),
        "position":np.repeat((1/x[:,0])[:,None],2,axis=1),
        "query_bigram_jaccard":np.repeat(x[:,4,None],2,axis=1)}
    params={"max_iter":80,"max_leaf_nodes":15,"min_samples_leaf":40,
            "learning_rate":.1,"l2_regularization":1.,"early_stopping":False,"random_state":SEED}
    for name,columns in (("gbdt_rank_only",len(CUSTOMER_RANK_FEATURES)),
                         ("gbdt_with_history",len(CUSTOMER_FEATURES))):
        value=[]
        for h in range(2):
            model=HistGradientBoostingClassifier(**params)
            model.fit(x[fit,:columns],y[fit,h],sample_weight=weights)
            value.append(model.predict_proba(x[:,:columns])[:,list(model.classes_).index(True)])
        scores[name]=np.column_stack(value)
        print(json.dumps({"phase":"customer_model","model":name}),flush=True)
    metrics={};thresholds={};counts_by_model={};preds={}
    for name,score in scores.items():
        threshold=([1.,1.] if name=="always_no_action" else
                   [threshold_on_dev(score[dev,h],y[dev,h]) for h in range(2)])
        prediction=score>=threshold
        counts=request_counts(y,prediction,offsets)
        preds[name]=prediction;counts_by_model[name]=counts
        metrics[name]={part:action_metrics(counts[partitions==part]) for part in ("fit","dev","audit")}
        metrics[name]["audit_ranking"]=ranked_metrics(score,y,offsets,audit)
        metrics[name]["audit_by_behavior"]={b:action_metrics(counts[audit & np.asarray([r["behavior"]==b for r in meta])])
            for b in sorted({r["behavior"] for r in meta}) if any(audit & np.asarray([r["behavior"]==b for r in meta]))}
        metrics[name]["audit_by_gate"]={g:action_metrics(counts[audit & np.asarray([r["gate"]==g for r in meta])])
            for g in ("explainable","ambiguous") if any(audit & np.asarray([r["gate"]==g for r in meta]))}
        thresholds[name]=threshold
    comparisons={name:paired_f1_interval(counts_by_model["gbdt_with_history"][audit],counts_by_model[name][audit])
                 for name in ("position","query_bigram_jaccard","gbdt_rank_only","always_no_action")}
    outputs=[]
    for i in np.flatnonzero(audit):
        a,b=offsets[i:i+2]
        outputs.append({**meta[i],"target":{"click":ids[a:b][y[a:b,0]].tolist(),
                                          "purchase":ids[a:b][y[a:b,1]].tolist()},
            "predictions":{name:{"click":ids[a:b][p[a:b,0]].tolist(),"purchase":ids[a:b][p[a:b,1]].tolist()}
                           for name,p in preds.items()}})
    dump_rows(root/"customer-audit-predictions.jsonl",outputs)
    np.savez_compressed(root/"customer-scores.npz",**scores)
    membership={part:{"requests":sum(partitions==part).item(),
        "behaviors":dict(Counter(r["behavior"] for r in meta if r["partition"]==part)),
        "cutoff_range":[min(r["cutoff"] for r in meta if r["partition"]==part),
                        max(r["cutoff"] for r in meta if r["partition"]==part)]} for part in ("fit","dev","audit")}
    return {"membership":membership,"gbdt_parameters":params,"thresholds_selected_on_dev_micro_f1":thresholds,
            "metrics":metrics,"paired_audit_delta_history_gbdt":comparisons,
            "note":"Full original exposures and multi-action labels; request-equal fit weights; global dev threshold per independent head."}


def classification_metrics(actual,prediction,classes):
    matrix=confusion_matrix(actual,prediction,labels=classes)
    recall=recall_score(actual,prediction,labels=classes,average=None,zero_division=0)
    return {"n":len(actual),"accuracy":float(accuracy_score(actual,prediction)),
        "balanced_accuracy":float(balanced_accuracy_score(actual,prediction)),
        "macro_f1":float(f1_score(actual,prediction,labels=classes,average="macro",zero_division=0)),
        "recall":{str(c):float(v) for c,v in zip(classes,recall)},"confusion":matrix.tolist()}


def run_seller(args,root):
    cases=read(args.seller_cases)
    require(len(cases)==320 and all(r["source_split"]=="train" for r in cases),"Frozen 320 Train Seller cases required")
    feature_rows=[];actual=[];meta=[]
    for case in cases:
        view=seller_view(case["context"])
        p=view["owned_products"][0];previous=p["quote"]["last_valid_price_raw"]
        target=case["target"]["prices"][0]["price_raw"]
        label=int(target>previous)-int(target<previous)
        require({"keep":0,"up":1,"down":-1}[case["stratum"]]==label,"Seller stratum mismatch")
        feature_rows.append(seller_features(view));actual.append(label)
        meta.append({"case_id":case["case_id"],"partition":case["partition"],"stratum":case["stratum"],
            "actor_id":case["actor_id"],"cutoff":case["context"]["history_cutoff_exclusive"]})
    actual=np.asarray(actual)
    partitions=np.asarray([r["partition"] for r in meta])
    # Feature vocabulary is fitted on fit only; missing means NaN, never an observed zero.
    keys=sorted({k for r,p in zip(feature_rows,partitions) if p=="fit" for k in r})
    x=np.asarray([[r.get(k,np.nan) for k in keys] for r in feature_rows],dtype=np.float64)
    dump_rows(root/"seller-features.jsonl",[{"case":m,"features":r,"direction":int(a)}
                                              for m,r,a in zip(meta,feature_rows,actual)])
    tasks={}
    grids=[{"max_leaf_nodes":3,"max_depth":2},{"max_leaf_nodes":7,"max_depth":3}]
    for task,eligible,classes in (("three_way",np.ones(len(cases),dtype=bool),[-1,0,1]),
                                  ("up_vs_down",actual!=0,[-1,1])):
        fit=(partitions=="fit") & eligible;dev=(partitions=="dev") & eligible;audit=(partitions=="audit") & eligible
        majority=int(Counter(actual[fit]).most_common(1)[0][0])
        predictions={"majority":np.full(len(cases),majority,dtype=int)}
        candidate_metrics=[];best=None;best_score=-1
        for grid in grids:
            params={**grid,"max_iter":60,"min_samples_leaf":8,"learning_rate":.1,
                    "l2_regularization":2.,"early_stopping":False,"random_state":SEED}
            model=HistGradientBoostingClassifier(**params).fit(x[fit],actual[fit])
            prediction=model.predict(x)
            score=classification_metrics(actual[dev],prediction[dev],classes)
            candidate_metrics.append({"parameters":params,"dev":score})
            if score["macro_f1"]>best_score:
                best_score=score["macro_f1"];best=(params,prediction)
        predictions["gbdt"]=best[1]
        metrics={name:{part:classification_metrics(actual[(partitions==part)&eligible],
                         pred[(partitions==part)&eligible],classes) for part in ("fit","dev","audit")}
                 for name,pred in predictions.items()}
        # Seller bootstrap units are actors, preserving same-shop dependence.
        actors=sorted({meta[i]["actor_id"] for i in np.flatnonzero(audit)})
        correct=[np.asarray([sum((actual[i]==predictions[name][i]) for i in np.flatnonzero(audit)
                                  if meta[i]["actor_id"]==a),
                             sum(audit[i] and meta[i]["actor_id"]==a for i in range(len(meta)))])
                 for name in ("gbdt","majority") for a in actors]
        correct=np.asarray(correct).reshape(2,len(actors),2)
        rng=np.random.default_rng(SEED);deltas=[]
        for _ in range(1000):
            sample=rng.integers(0,len(actors),len(actors));values=correct[:,sample].sum(axis=1)
            deltas.append(float(values[0,0]/values[0,1]-values[1,0]/values[1,1]))
        ci=[float(v) for v in np.quantile(deltas,[.025,.975])]
        tasks[task]={"classes":classes,"fit_majority":majority,"metrics":metrics,"development_grid":candidate_metrics,
            "selected_parameters":best[0],"audit_accuracy_delta":{"delta":metrics["gbdt"]["audit"]["accuracy"]-metrics["majority"]["audit"]["accuracy"],
            "ci95":ci,"resampling_unit":"seller_id","clusters":len(actors)}}
        dump_rows(root/("seller-"+task+"-audit-predictions.jsonl"),[
            {**meta[i],"actual":int(actual[i]),"predictions":{k:int(v[i]) for k,v in predictions.items()}}
            for i in np.flatnonzero(audit)])
    return {"requests":len(cases),"numeric_features":keys,
        "membership":{part:dict(Counter(str(actual[i]) for i in range(len(cases)) if partitions[i]==part))
                      for part in ("fit","dev","audit")},"tasks":tasks,
        "note":"Existing behavior-stratified, seller-balanced cohort; not population accuracy. Up/down-only is conditional on an actual change, not a deployable change detector."}


def run(args):
    require(not args.output.exists(),"Use a fresh dated output directory")
    args.output.mkdir(parents=True)
    started=time.monotonic()
    save(args.output/"settings.json",{"seed":SEED,"customer_audit":str(args.customer_audit),
        "seller_cases":str(args.seller_cases),"seller_cases_sha256":sha256(args.seller_cases),
        "source_sha256":{str(p):sha256(p) for p in (Path(__file__),Path("agent_simulation/evaluation/signal_baselines.py"))},
        "llm_calls":0,"gpu_used":False,"llm_training":False,"cpu_baseline_fitting":True})
    x,y,offsets,ids,meta=extract_customer(args,args.output)
    customer=run_customer(x,y,offsets,ids,meta,args.output)
    save(args.output/"customer-report.json",customer)
    seller=run_seller(args,args.output)
    save(args.output/"seller-report.json",seller)
    report={"customer":customer,"seller":seller,"seconds":time.monotonic()-started,
        "llm_calls":0,"gpu_used":False,"llm_training":False,"cpu_baseline_fitting":True,
        "limitations":["Predictive performance is an empirical diagnostic, not a proof of the information ceiling.",
        "No gain can also reflect model/feature encoding limits or sampling uncertainty.",
        "Customer shortlist CoT experiments use a different candidate protocol; these results use full exposures.",
        "Customer position is source-array order; real UI rank is not confirmed.",
        "Customer selected cohort and Seller stratified cohort are not natural population distributions.",
        "Only provided numeric/lexical features are encoded; no semantic embeddings or full-text learned representation."]}
    save(args.output/"report.json",report)
    save(args.output/"completed.json",{"customer_requests":len(meta),"seller_requests":320,
        "report_sha256":sha256(args.output/"report.json"),"llm_calls":0,"gpu_used":False})
    print(json.dumps({"phase":"complete","seconds":report["seconds"],"output":str(args.output)}),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--customer-audit",type=Path,default=Path("tmp/customer-selection-gate-6313-20261129"))
    p.add_argument("--seller-cases",type=Path,default=Path("tmp/seller-readable-20261129/cases.jsonl"))
    p.add_argument("--output",type=Path,required=True)
    run(p.parse_args())

if __name__=="__main__":main()
