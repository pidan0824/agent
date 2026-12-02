"""Observed-action SFT controls and parent-level evaluation of sampling variants.

This isolates sampling from teacher-rationale errors. CoT generation/export uses
the same frozen variants through star_curation and is a separate experiment.
"""
import argparse
import asyncio
from collections import defaultdict
from contextlib import closing
import json
import math
from pathlib import Path
import time

from agent_simulation.data.common import require,sha256,canonical_digest
from agent_simulation.data.releases import published_directory,write_rows,write_json
from agent_simulation.evaluation.star_requests import load_release
from agent_simulation.datasets.customer_candidate_sampling import MIXED_SHORTLIST
from agent_simulation.evaluation.customer_request_metrics import response_metrics
from agent_simulation.evaluation.customer_run import RowJournal,run_lock
from agent_simulation.agents.schemas import strict_json,validate_arguments,ArgumentValidationError
from agent_simulation.inference.client import ModelOutputError
from agent_simulation.logs import write_report


def export_actions(args):
    suite=json.loads((args.suite/'manifest.json').read_text())
    variants=[v for v in suite['releases'] if v not in ('dev','audit')]
    from agent_simulation.inference.requests import load_tokenizer
    from agent_simulation.datasets.trajectory import encode_record,IGNORE_INDEX
    tokenizer=load_tokenizer(suite['identity']['tokenizer'],local_files_only=True)
    with published_directory(args.output) as out:
        report={}
        for variant in variants:
            cases,manifest=load_release(args.suite/variant)
            require(all(c['partition']=='fit' for c in cases),'Training export contains heldout')
            target=out/variant;target.mkdir()
            report[variant]={}
            for role in ('customer','seller'):
                selected=[c for c in cases if c['role']==role]
                records=[]
                comparison_id=canonical_digest([manifest['cases_sha256'],role,'sampling-action-control'])
                for c in selected:
                    req=c['direct_request']
                    messages=req['messages']+[dict(role='assistant',content=json.dumps(c['target'],ensure_ascii=False,separators=(',',':')))]
                    records.append({**{k:c[k] for k in ('case_id','role','stage','actor_id','source_request_id',
                        'source_split','partition','dataset_manifest_sha256','action_mode','scene_id','evaluation_protocol') if k in c},
                        **{k:c[k] for k in ('source_response_target','candidate_item_ids') if k in c},
                        'tools':[],'messages':messages,'initial_state_id':canonical_digest(req['messages']),
                        'trajectory_id':canonical_digest([c['stage'],c['source_request_id'],messages]),'comparison_id':comparison_id,
                        'sft_objective':'action_only','response_style':'direct','generation_mode':'observed',
                        'sampling_component':c.get('sampling_component'),'sampling_variant':variant})
                write_rows(target/(role+'.jsonl'),records)
                encoded=[encode_record(r,'sft',tokenizer,max_length=suite['identity']['context_limit']) for r in records]
                turns=[turn for value in encoded for turn in value['trajectory'].turns]
                lengths=[len(turn.input_ids) for turn in turns]
                report[variant][role]=dict(records=len(records),
                    parents=len({(c['stage'],c['source_request_id']) for c in selected}),
                    tokens=dict(processed_nonpadding=sum(lengths),maximum_sequence=max(lengths),
                        assistant_supervised=sum(label!=IGNORE_INDEX for turn in turns for label in turn.labels)),
                    sha256=sha256(target/(role+'.jsonl')))
        write_json(out/'manifest.json',dict(protocol='sampling-action-sft-v1',suite_sha256=sha256(args.suite/'manifest.json'),
            variants=report,objective='Observed-action-only sampling control, not CoT SFT',
            no_teacher_calls=True,positive_loss_multipliers=1,
            budget_protocol='Matched parent counts and optimizer steps; actual processed/supervised tokens reported, not fixed-compute',
            selection_rule='Report paired primary metrics, action bias, purchase misses, multi-item recall and false price changes; retain natural baseline when no clear non-dominated improvement is established.'))
    print(json.dumps(report,ensure_ascii=False))


def aggregate(cases,records):
    by_id={r['case_id']:r for r in records}
    require(set(by_id)=={c['case_id'] for c in cases} and len(by_id)==len(records),'Evaluation must cover every frozen case exactly once')
    responses=defaultdict(list);sellers=[];queries=[]
    for c in cases:
        r=by_id[c['case_id']]
        if c['stage']=='response':responses[str(c['source_request_id'])].append((c,r))
        elif c['stage']=='seller':
            item=c['target']['prices'][0]['item_id'];truth=c['target']['prices'][0]['price_raw']
            old=c['previous_prices'][str(item)]
            pred=r['prediction']['prices'][0]['price_raw'] if r['status']=='ok' else None
            actual='keep' if truth==old else 'up' if truth>old else 'down'
            guessed=None if pred is None else 'keep' if pred==old else 'up' if pred>old else 'down'
            sellers.append(dict(parent_id=str(c['source_request_id']),target=truth,prediction=pred,previous=old,
                actual_direction=actual,predicted_direction=guessed,valid=pred is not None,
                relative_absolute_error=abs(pred-truth)/truth if pred is not None else None,
                direction_match=guessed==actual, false_change=actual=='keep' and guessed not in ('keep',None)))
        else:
            predicted=r['prediction']['query'] if r['status']=='ok' else None
            queries.append(dict(parent_id=str(c['source_request_id']),target=c['target']['query'],
                prediction=predicted,exact=predicted==c['target']['query'],valid=predicted is not None))
    rows=[]
    for pid,children in responses.items():
        counts={c['batch_count'] for c,r in children}
        require(len(counts)==1 and len(children)==next(iter(counts)),'Incomplete parent exposure batches')
        require({c['batch_index'] for c,r in children}==set(range(len(children))),'Repeated exposure batch')
        targets={canonical_digest(c['source_response_target']) for c,r in children}
        require(len(targets)==1,'Parent targets differ between batches')
        target=children[0][0]['source_response_target']
        valid=all(r['status']=='ok' for c,r in children)
        prediction={k:sorted({x for c,r in children if r['status']=='ok' for x in r['prediction'][k]})
                    for k in ('clicked_item_ids','purchased_item_ids')}
        actual_union=set(target['clicked_item_ids']+target['purchased_item_ids'])
        pred_union=set(prediction['clicked_item_ids']+prediction['purchased_item_ids']) if valid else set()
        f1=[]
        for k in prediction:
            a=set(target[k]);p=set(prediction[k]) if valid else set()
            f1.append(2*len(a&p)/(len(a)+len(p)) if a or p else float(valid))
        rows.append(dict(parent_id=pid,target=target,prediction=prediction,status='ok' if valid else 'invalid',
            mean_action_f1=sum(f1)/2,multi_item=len(actual_union)>1,multi_hits=len(actual_union&pred_union),
            multi_total=len(actual_union),purchase_missed=bool(target['purchased_item_ids']) and
                (not valid or not set(target['purchased_item_ids'])&set(prediction['purchased_item_ids']))))
    metrics=response_metrics(rows)
    metrics['evaluation_unit']='parent_request; all exposure batches merged; any invalid batch invalidates its parent'
    n=len(rows)
    if n:
        metrics['mean_action_f1']=sum(r['mean_action_f1'] for r in rows)/n
        metrics['action_rate_bias']={k:sum((bool(r['prediction'][k]) if r['status']=='ok' else False)-bool(r['target'][k])
            for r in rows)/n for k in ('clicked_item_ids','purchased_item_ids')}
        buyers=[r for r in rows if r['target']['purchased_item_ids']]
        metrics['purchase_request_miss_rate']=sum(r['purchase_missed'] for r in buyers)/len(buyers) if buyers else None
        multi=[r for r in rows if r['multi_item']]
        metrics['multi_item_parent_count']=len(multi)
        metrics['multi_item_union_recall']=sum(r['multi_hits'] for r in multi)/sum(r['multi_total'] for r in multi) if multi else None
    valid_s=[r for r in sellers if r['valid']]
    stable=[r for r in sellers if r['actual_direction']=='keep']
    change=[r for r in sellers if r['actual_direction']!='keep']
    seller=dict(parents=len(sellers),invalid=len(sellers)-len(valid_s),
        mean_relative_absolute_error=sum(r['relative_absolute_error'] for r in valid_s)/len(valid_s) if valid_s else None,
        error_denominator='valid predictions; invalid count reported separately; failed arms cannot be recommended',
        direction_accuracy=sum(r['direction_match'] for r in sellers)/len(sellers) if sellers else None,
        false_change_rate=sum(r['false_change'] for r in stable)/len(stable) if stable else None,
        changed_parent_count=len(change),change_direction_recall=sum(r['direction_match'] for r in change)/len(change) if change else None,
        by_direction={d:dict(n=sum(r['actual_direction']==d for r in sellers),
            correct=sum(r['actual_direction']==d and r['direction_match'] for r in sellers)) for d in ('keep','up','down')})
    query=dict(parents=len(queries),exact=sum(r['exact'] for r in queries)/len(queries) if queries else None,
               invalid=sum(not r['valid'] for r in queries),
               interpretation='Exact query wording is descriptive, not a semantic quality or selection criterion')
    if queries:
        from agent_simulation.evaluation.query_metrics import query_metrics
        query_rows=[dict(sample_id=r['parent_id'],status='ok' if r['valid'] else 'invalid',
                         prediction={'query':r['prediction']},target={'query':r['target']}) for r in queries]
        semantic=query_metrics(query_rows,[r for r in query_rows if r['status']=='ok'])
        query.update(semantic)
        for row in queries:
            row['semantic_similarity']=semantic['semantic_similarity_by_sample'][row['parent_id']]
    return dict(response=metrics,seller=seller,query=query),dict(response=rows,seller=sellers,query=queries)


async def predict(client, request, task_id):
    """Only model-output failures become invalid samples; request/service failures propagate."""
    try:
        reply=await client.acomplete(request,call_id=task_id)
    except ModelOutputError as exc:
        return exc.raw_output,None,f'{type(exc).__name__}: {exc}'
    try:
        require(reply.get('role')=='assistant' and not reply.get('tool_calls')
                and isinstance(reply.get('content'),str),'Expected a final assistant JSON message')
        prediction=strict_json(reply['content'])
        validate_arguments(prediction,request['final_schema'])
    except (ArgumentValidationError,ValueError) as exc:
        return reply,None,f'{type(exc).__name__}: {exc}'
    return reply,prediction,None


async def evaluate_async(args):
    from agent_simulation.inference.agentic import AgenticClient
    from agent_simulation.inference.requests import load_tokenizer,prepare_request
    cases,manifest=load_release(args.release)
    cases=[c for c in cases if c['role']==args.role]
    require(cases and all(c['partition']=='dev' for c in cases),'Development evaluation only')
    require(all(c['evaluation_protocol']==MIXED_SHORTLIST for c in cases if c['stage']=='response'),
            'Sampling comparison requires the same frozen shortlist protocol as training; full exposure is diagnostic only')
    training=json.loads((args.training/'config.json').read_text()) if args.training else None
    require((args.variant=='zero_shot')==(training is None),'SFT variants require a completed training identity')
    if training is not None:
        require(json.loads((args.training/'result.json').read_text())['status']=='completed','Incomplete training')
    control=None if training is None else dict(base_config_sha256=training['identity']['base_config_sha256'],base_weight_sha256=training['identity']['base_weight_sha256'],hyperparameters={k:training['options'][k] for k in ('seed','epochs','rank','learning_rate','batch_size','accumulation','click_weight','purchase_weight','response_decision_weight','rationale_weight','tool_weight','format_weight','dtype','gradient_checkpointing','max_length')},steps=json.loads((args.training/'result.json').read_text())['steps'])
    identity=dict(variant=args.variant,training_control=control,cases_sha256=manifest['cases_sha256'],population_sampling_sha256=manifest['population_sampling_sha256'],
        role=args.role,candidate_protocol=MIXED_SHORTLIST if args.role=='customer' else 'pricing',model=args.model,url=args.url,style='direct',seed=42,temperature=0,max_new_tokens=args.max_new_tokens,
        training_manifest_sha256=sha256(args.training/'config.json') if args.training else None)
    if args.output.exists():
        require(args.resume and json.loads((args.output/'run.json').read_text())==identity,'Evaluation settings changed')
    else:
        args.output.mkdir(parents=True);write_json(args.output/'run.json',identity)
    with run_lock(args.output),closing(RowJournal(args.output/'records.jsonl')) as journal:
        tasks=[(c,canonical_digest([identity,c['case_id'],c['direct_request']])) for c in cases]
        pending=[(c,key) for c,key in tasks if journal.get(key) is None]
        if pending:
            tokenizer=load_tokenizer(manifest['tokenizer'],local_files_only=True)
            # The release's capacity_blocked describes label-conditioned CoT.
            # This experiment sends only the frozen direct action request.
            for c,_ in pending:
                req=c['direct_request']
                _,count=prepare_request(req['messages'],req.get('tools',[]),tokenizer,
                                        max_output_tokens=args.max_new_tokens)
                require(count+args.max_new_tokens<=manifest['context_limit'],
                        f"Direct request exceeds served context: {c['case_id']}")
            with closing(AgenticClient(args.url,args.model,tokenizer,max_new_tokens=args.max_new_tokens,
                temperature=0,seed=42,context_limit=manifest['context_limit'],timeout=args.timeout)) as client:
                client.check_models()
                semaphore=asyncio.Semaphore(args.concurrency)
                async def one(c,task_id):
                    async with semaphore:
                        start=time.monotonic()
                        reply,prediction,error=await predict(client,c['direct_request'],task_id)
                        journal.append(dict(task_id=task_id,case_id=c['case_id'],prediction=prediction,
                            status='ok' if error is None else 'invalid',error=error,reply=reply,
                            seconds=time.monotonic()-start,request_sha256=canonical_digest(c['direct_request'])))
                        if len(journal.rows)%25==0:
                            print(json.dumps(dict(completed=len(journal.rows),total=len(cases))),flush=True)
                await asyncio.gather(*(one(c,key) for c,key in pending))
        records=list(journal.rows.values())
        metrics,parents=aggregate(cases,records)
        write_report(args.output/'metrics.json',metrics)
        write_report(args.output/'parents.json',parents)
        write_report(args.output/'manifest.json',dict(**identity,
            records_sha256=sha256(args.output/'records.jsonl'),parents_sha256=sha256(args.output/'parents.json'),
            metrics=metrics,status='complete',cases=len(cases)))
    print(json.dumps(metrics,ensure_ascii=False))

def paired_interval(values, *, seed=42, resamples=2000):
    import random
    require(bool(values) and all(math.isfinite(v) for v in values),'Paired metric has no valid support')
    rng=random.Random(seed);n=len(values)
    draws=sorted(sum(values[rng.randrange(n)] for _ in range(n))/n for _ in range(resamples))
    return dict(mean=sum(values)/n,low=draws[int(.025*resamples)],high=draws[min(resamples-1,int(.975*resamples))],parents=n)


def compare_runs(args):
    runs={}
    for directory in args.evaluations:
        manifest=json.loads((directory/'manifest.json').read_text())
        require(manifest['status']=='complete','Incomplete development run')
        require(sha256(directory/'parents.json')==manifest['parents_sha256'] and
                sha256(directory/'records.jsonl')==manifest['records_sha256'],'Evaluation artifacts changed')
        key=(manifest['role'],manifest['variant'])
        require(key not in runs,'Repeated role/variant evaluation')
        runs[key]=(manifest,json.loads((directory/'parents.json').read_text()),directory)
    report={}
    for role in ('customer','seller'):
        group={v:r for (r_role,v),r in runs.items() if r_role==role}
        require('natural' in group and 'zero_shot' in group,'Compare natural SFT and zero-shot controls for both roles')
        if role=='customer':
            require(all(m.get('candidate_protocol')==MIXED_SHORTLIST for m,_,_ in group.values()),
                    'Full-exposure or unspecified Customer reports cannot select shortlist sampling strength')
        reference,base,_=group['natural']
        metrics_key='response' if role=='customer' else 'seller'
        baseline=reference['metrics'][metrics_key]
        comparisons={}
        eligible=[]
        for variant,(manifest,parents,path) in group.items():
            for field in ('cases_sha256','population_sampling_sha256','style','seed','temperature','max_new_tokens'):
                require(manifest[field]==reference[field],f'Non-paired evaluation setting: {field}')
            if variant!='zero_shot':
                require(manifest['training_control']==reference['training_control'],'Training hyperparameters or base differ')
            expected={r['parent_id'] for r in base[metrics_key]}
            actual={r['parent_id'] for r in parents[metrics_key]}
            require(actual==expected,'Unpaired evaluation parents')
            by_id={r['parent_id']:r for r in parents[metrics_key]}
            key='mean_action_f1' if role=='customer' else 'relative_absolute_error'
            # Customer F1 already gives invalid parents zero credit, so it remains paired
            # over all attempts. A missing Seller price has no numeric error to subtract.
            valid=(role=='customer' or
                   not manifest['metrics'][metrics_key]['invalid'] and not baseline['invalid'])
            deltas=[by_id[r['parent_id']][key]-r[key] for r in base[metrics_key]] if valid else []
            interval=paired_interval(deltas) if deltas else None
            m=manifest['metrics'][metrics_key]
            checks={'invalid_not_worse':m['invalid']<=baseline['invalid']}
            if role=='customer':
                checks['purchase_miss_not_worse']=(m['purchase_request_miss_rate'] is not None and
                    baseline['purchase_request_miss_rate'] is not None and m['purchase_request_miss_rate']<=baseline['purchase_request_miss_rate'])
                checks['multi_item_recall_not_worse']=(m['multi_item_union_recall'] is not None and
                    baseline['multi_item_union_recall'] is not None and m['multi_item_union_recall']>=baseline['multi_item_union_recall'])
                checks['action_bias_not_worse']=all(abs(m['action_rate_bias'][f])<=abs(baseline['action_rate_bias'][f]) for f in m['action_rate_bias'])
                clear=interval is not None and interval['low']>0
            else:
                checks['false_change_not_worse']=(m['false_change_rate'] is not None and baseline['false_change_rate'] is not None and
                    m['false_change_rate']<=baseline['false_change_rate'])
                checks['change_direction_recall_not_worse']=(m['change_direction_recall'] is not None and
                    baseline['change_direction_recall'] is not None and m['change_direction_recall']>=baseline['change_direction_recall'])
                clear=interval is not None and interval['high']<0
            supported=valid and clear and all(checks.values())
            comparisons[variant]=dict(metrics=m,paired_primary_difference=interval,diagnostics=checks,
                clear_improvement_over_natural=supported,
                inference='Exploratory parent bootstrap; repeated users/shops and multiple candidate strengths limit certainty')
            if supported and variant not in ('natural','zero_shot'):
                eligible.append((interval['mean'] if role=='customer' else -interval['mean'],variant))
        chosen=max(eligible)[1] if eligible else 'natural'
        if role=='customer':
            empty=dict(clicked_item_ids=[],purchased_item_ids=[])
            simple=response_metrics(dict(target=r['target'],prediction=empty,status='ok') for r in base['response'])
            simple['mean_action_f1']=sum(h['scene_macro_f1_empty_match_one'] for h in simple['by_head'].values())/2
            simple_reference=dict(strategy='always_no_action',metrics=simple)
        else:
            rows=base['seller']
            simple_reference=dict(strategy='always_keep_previous_price',metrics=dict(
                parents=len(rows),mean_relative_absolute_error=sum(abs(r['previous']-r['target'])/r['target'] for r in rows)/len(rows),
                direction_accuracy=sum(r['actual_direction']=='keep' for r in rows)/len(rows),
                false_change_rate=0,change_direction_recall=0 if any(r['actual_direction']!='keep' for r in rows) else None))
        report[role]=dict(recommended_variant=chosen,comparisons=comparisons,simple_reference=simple_reference,
            conclusion='Observed a clear supported improvement in this pilot' if eligible else
                       'No clear supported improvement; retain natural control, not a claim that 0 is globally optimal')
    with published_directory(args.output) as out:
        write_json(out/'manifest.json',dict(protocol='sampling-strength-development-comparison-v1',
            runs={str(path):sha256(path/'manifest.json') for _,_,path in runs.values()},report=report,
            audit_used=False,training_objective='observed-action sampling control'))
    print(json.dumps(report,ensure_ascii=False))

def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    s=sub.add_parser('export-actions');s.add_argument('--suite',type=Path,required=True);s.add_argument('--output',type=Path,required=True)
    s=sub.add_parser('evaluate');s.add_argument('--release',type=Path,required=True);s.add_argument('--role',choices=('customer','seller'),required=True)
    s.add_argument('--output',type=Path,required=True);s.add_argument('--model',required=True);s.add_argument('--url',required=True)
    s.add_argument('--variant',required=True);s.add_argument('--training',type=Path);s.add_argument('--resume',action='store_true')
    s.add_argument('--concurrency',type=int,default=4);s.add_argument('--max-new-tokens',type=int,default=512)
    s.add_argument('--timeout',type=float,default=180)
    s=sub.add_parser('compare');s.add_argument('--evaluations',type=Path,nargs='+',required=True);s.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    if args.command=='export-actions':export_actions(args)
    elif args.command=='compare':compare_runs(args)
    else:
        require(args.concurrency>0,'Concurrency must be positive')
        asyncio.run(evaluate_async(args))

if __name__=='__main__':main()
