"""Freeze sampled parents through the production Agent context builders."""
from collections import Counter
from contextlib import closing
from copy import deepcopy
import json
from pathlib import Path

from agent_simulation.agents.context.requests import PROTOCOL, freeze_request
from agent_simulation.data.catalog import Catalog
from agent_simulation.data.common import require, sha256, canonical_digest, write_json_atomic
from agent_simulation.data.releases import published_directory, write_rows, write_json
from agent_simulation.datasets.samples.customer import sample_from_request
from agent_simulation.datasets.samples.seller import seller_sample
from agent_simulation.datasets.population_sampling import load_sampling
from agent_simulation.datasets.customer_scenes import prepare_scenes
from agent_simulation.datasets.customer_candidate_sampling import MIXED_SHORTLIST
from agent_simulation.datasets.customer_recall import load_recall_policy
from agent_simulation.datasets.cot_selection import describe
from agent_simulation.environment.batching import response_batches
from agent_simulation.evaluation.shared_context import bind_case
from agent_simulation.evaluation.customer_run import RowJournal,run_lock
from agent_simulation.evaluation.star_requests import request_for
from agent_simulation.inference.requests import load_tokenizer, prompt_tokens, input_token_budget


def teacher_input_reserve(tokenizer, max_new_tokens):
    """Reserve the private instruction plus an action bounded by the output budget.

    The reserve uses public configuration, never the observed label, so batch
    membership cannot encode the number of actual clicks or purchases.
    """
    from agent_simulation.agents.prompts.rationale import conditioned_instruction
    appendix={'role':'user','content':conditioned_instruction('{}','response')}
    return len(prompt_tokens([appendix],[],tokenizer))+max_new_tokens


def customer_parent_cases(catalog, raw, *, stage, partition, tokenizer, max_new_tokens,
                          source_hash, candidate=None, response_match_policy='purchase_compatible'):
    sid=raw['session_id']
    sample_query,sample_response=sample_from_request(catalog.config.dataset,sid,raw,stage=stage,render=False)
    sample=sample_query if stage=='query' else sample_response
    state=sample['input']
    common=dict(role='customer',stage=stage,actor_id=state['profile']['user_id'],source_request_id=sid,
                source_split='train',partition=partition,dataset_manifest_sha256=source_hash,
                history_cutoff_exclusive=state['history_cutoff_exclusive'])
    if stage=='query':
        case=dict(common,case_id=f'query:{sid}',scene_id=str(sid),stratum='query',
                  target=sample['target'],source_input=state)
        return [bind_case(case,freeze_request(state,stage='query'))]
    state['response_action_mode']='multi_item'
    full_target=deepcopy(raw['response_target'])
    batches=response_batches(state,tokenizer,max_output_tokens=max_new_tokens,response_style='cot',
                             reserved_input_tokens=teacher_input_reserve(tokenizer,max_new_tokens))
    result=[]
    for i,(batch,messages) in enumerate(batches):
        ids=[p['item_id'] for p in batch['displayed_items']]
        target={k:[item for item in v if item in ids] for k,v in full_target.items()}
        scene=(candidate['scene_id'] if candidate else f'{sid}:full')
        case_id='response:'+scene+(f':batch:{i+1}' if len(batches)>1 else '')
        case=dict(common,case_id=case_id,scene_id=scene,candidate_item_ids=ids,target=target,
                  source_response_target=full_target,source_input=batch,action_match_policy=response_match_policy,
                  evaluation_protocol=candidate['protocol'] if candidate else 'full_recorded_exposures',
                  price_policy='Current request exposure prices',batch_index=i,batch_count=len(batches),
                  stratum=('click_purchase' if target['clicked_item_ids'] and target['purchased_item_ids'] else
                           'click_only' if target['clicked_item_ids'] else 'purchase_only' if target['purchased_item_ids'] else 'no_action'))
        if candidate is not None:
            case['candidate_sampling']=deepcopy(candidate)
        result.append(bind_case(case,freeze_request(batch,stage='response',messages=messages)))
    recovered={k:{x for c in result for x in c['target'][k]} for k in full_target}
    require(all(recovered[k]==set(full_target[k]) for k in full_target),'Batching lost observed actions')
    require(len([x for c in result for x in c['candidate_item_ids']])==len(state['displayed_items']),
            'Batching lost or duplicated candidates')
    return result


def seller_parent_case(catalog, row, source_hash):
    sample=seller_sample(catalog,row['actor_id'],row['item_id'],row['history_cutoff_exclusive'])
    target={'prices':[{'item_id':row['item_id'],'price_raw':row['target_price_raw']}]}
    require(sample['target']==target,'Seller frozen parent target differs from catalog')
    case=dict(case_id=f"seller:{row['actor_id']}:{row['item_id']}:{row['history_cutoff_exclusive']}",
              role='seller',stage='seller',actor_id=row['actor_id'],source_request_id=row['parent_id'],
              source_split='train',partition=row['partition'],stratum=row['scene'],target=target,
              history_cutoff_exclusive=row['history_cutoff_exclusive'],
              previous_prices={str(row['item_id']):row['previous_price_raw']},
              source_input=sample['input'],dataset_manifest_sha256=source_hash)
    return bind_case(case,freeze_request(sample['input'],stage='seller'))


def write_context_release(out,cases,metadata,tokenizer,policy):
    """Screen fit parents once, then publish their unchanged frozen requests."""
    diagnostics=[describe(c,policy) for c in cases]
    def parent(c):
        return (c['partition'],c['stage'],str(c.get('source_request_id',c['case_id'])))
    rejected_parents={parent(c) for c,d in zip(cases,diagnostics)
                      if c['partition']=='fit' and policy['decision_information_filter']
                      and not d['decision_information']['usable']}
    rejected=[c for c in cases if parent(c) in rejected_parents]
    retained=[c for c in cases if parent(c) not in rejected_parents]
    require(retained,'Decision-information screening left no usable cases')
    parent_scenes={parent(c):(c['stage'],d['scene']) for c,d in zip(cases,diagnostics)}
    before=Counter(parent_scenes.values())
    after=Counter(scene for key,scene in parent_scenes.items() if key not in rejected_parents)
    fit_after=Counter(scene for key,scene in parent_scenes.items() if key[0]=='fit' and key not in rejected_parents)
    shortfalls={stage:{scene:n-fit_after[stage,scene] for scene,n in minimum.items() if fit_after[stage,scene]<n}
                for stage,minimum in policy['scene_minimum'].items()} if any(c['partition']=='fit' for c in cases) else {}
    report=dict(enabled=policy['decision_information_filter'],scope='fit parents only',
        input_parents=len({parent(c) for c in cases}),accepted_parents=len({parent(c) for c in retained}),
        rejected_parents=len(rejected_parents),
        rejection_reasons=dict(Counter(reason for c,d in zip(cases,diagnostics) if parent(c) in rejected_parents
                                       for reason in d['decision_information']['reasons'])),
        scene_counts=[dict(stage=stage,scene=scene,before=n,after=after[stage,scene])
                      for (stage,scene),n in sorted(before.items())],
        scene_shortfalls={stage:missing for stage,missing in shortfalls.items() if missing})
    sizes=[dict(case_id=c['case_id'],
                input_tokens=len(prompt_tokens(c['student_request']['messages'],[],tokenizer)),
                conditioned_input_tokens=len(prompt_tokens(request_for(c,'answer_conditioned')['messages'],[],tokenizer))) for c in retained]
    limit=min(metadata['context_limit']-metadata['max_new_tokens'],input_token_budget(metadata['max_new_tokens']))
    blocked=[r['case_id'] for r in sizes if r['conditioned_input_tokens']>limit]
    write_rows(out/'cases.jsonl',retained)
    write_rows(out/'rejected-cases.jsonl',rejected)
    write_rows(out/'input-comparison.jsonl',sizes)
    write_rows(out/'information-diagnostics.jsonl',diagnostics)
    write_json(out/'selection-report.json',report)
    write_json(out/'manifest.json',dict(metadata,cases_sha256=sha256(out/'cases.jsonl'),
               quality_filter=any(c['partition']=='fit' for c in cases) and policy['decision_information_filter'],
               selection_report_sha256=sha256(out/'selection-report.json'),
               capacity_blocked=blocked,actual_cases=len(retained),actual_parents=report['accepted_parents']))
    return dict(cases=len(retained),parents=report['accepted_parents'],rejected_parents=len(rejected_parents),
                scene_shortfalls=report['scene_shortfalls'],capacity_blocked=blocked,
                manifest_sha256=sha256(out/'manifest.json'))


def prepare_shared(args):
    require(not args.output.exists(),f'Release already exists: {args.output}')
    groups,sampling=load_sampling(args.sampling_release)
    policy=sampling['policy']
    tokenizer=load_tokenizer(args.tokenizer,local_files_only=True)
    recall=load_recall_policy(args.recall_policy)
    sources={str(args.sampling_release/'manifest.json'):sha256(args.sampling_release/'manifest.json'),
             str(args.catalog/'manifest.json'):sha256(args.catalog/'manifest.json')}
    source_catalog=[digest for path,digest in sampling['sources'].items()
                    if Path(path).resolve()==(args.catalog/'manifest.json').resolve()]
    require(source_catalog==[sources[str(args.catalog/'manifest.json')]],'Sampling and context catalogs differ')
    wanted={name:rows for name,rows in groups.items()
            if (name in sampling['variants'] and 'fit' in args.partitions) or name in args.partitions}
    parents={}
    for rows in wanted.values():
        for r in rows:
            parents[(r['stage'],r['parent_id'])]=r
    identity=dict(sampling_sha256=sources[str(args.sampling_release/'manifest.json')],
                  catalog_sha256=sources[str(args.catalog/'manifest.json')],
                  tokenizer=str(args.tokenizer),max_new_tokens=args.max_new_tokens,context_limit=args.context_limit,
                  response_match_policy=args.response_match_policy,recall=recall,partitions=args.partitions,
                  code_sha256={p:sha256(Path(p)) for p in (
                      'experiments/shared_context.py','agent_simulation/datasets/customer_scenes.py',
                      'agent_simulation/agents/prompts/rationale.py','agent_simulation/environment/batching.py',
                      'agent_simulation/datasets/cot_selection.py','agent_simulation/datasets/selection_policy.py')})
    work=args.output.with_name(args.output.name+'.work');work.mkdir(parents=True,exist_ok=True)
    if (work/'identity.json').exists():
        require(json.loads((work/'identity.json').read_text())==identity,'Context work settings changed; use a new output')
    else:write_json(work/'identity.json',identity)
    with run_lock(work),closing(RowJournal(work/'parents.jsonl')) as journal, \
         closing(RowJournal(work/'raw-requests.jsonl')) as raw_journal,closing(Catalog(args.catalog)) as catalog:
        cached={tuple(record['key']):record['cases'] for record in journal.rows.values()}
        requests={}
        request_ids=sorted({pid for stage,pid in parents if stage!='seller'})
        for pid in request_ids:
            record=raw_journal.get(pid)
            if record is None:
                try:
                    raw=catalog.request(int(pid),all_prior=True)
                except Exception as error:
                    error.add_note(f'Loading Customer parent {pid}')
                    raise
                record=dict(task_id=pid,request=raw);raw_journal.append(record)
            requests[pid]=record['request']
            if len(requests)%25==0:
                print(json.dumps(dict(loaded_requests=len(requests),requests=len(request_ids))),flush=True)
        shortlists={}
        for partition in ('fit','dev','audit'):
            selected={pid:requests[pid] for (stage,pid),row in parents.items()
                      if stage=='response' and row['partition']==partition}
            if not selected:continue
            shortlist_path=work/f'shortlists-{partition}.json'
            if shortlist_path.exists():
                bundles=json.loads(shortlist_path.read_text())
            else:
                from agent_simulation.agents.retrieval.bge_encoder import bge_encoder
                encoder,_=bge_encoder(Path('models/bge-small-zh-v1.5'),device='cpu')
                # One shared builder per partition: fit variants share lists, and
                # changing the fit budget cannot change heldout candidate membership.
                bundles,skipped=prepare_scenes(catalog,list(selected.values()),encoder,seed=policy['seed'],
                    min_history=0,candidate_protocol=MIXED_SHORTLIST,recall_policy=recall)
                require(not skipped and all(len(b['response_scenes'])==1 for b in bundles),'Shortlist construction lost parents')
                write_json_atomic(shortlist_path,bundles)
            require({str(b['request']['session_id']) for b in bundles}==set(selected),'Shortlist membership changed')
            shortlists.update({str(b['request']['session_id']):b['response_scenes'][0] for b in bundles})
        for key,row in sorted(parents.items()):
            if key in cached:continue
            stage,pid=key
            if stage=='seller':
                cases=[seller_parent_case(catalog,row,sources[str(args.catalog/'manifest.json')])]
            else:
                raw=requests[pid];candidate=None
                if stage=='response':
                    child=shortlists[pid];raw=child['request'];candidate=child['candidate']
                cases=customer_parent_cases(catalog,raw,stage=stage,partition=row['partition'],tokenizer=tokenizer,
                    max_new_tokens=args.max_new_tokens,source_hash=sources[str(args.catalog/'manifest.json')],
                    candidate=candidate,response_match_policy=args.response_match_policy)
            cached[key]=cases
            journal.append(dict(task_id=canonical_digest(key),key=list(key),cases=cases))
            print(json.dumps(dict(prepared=len(cached),parents=len(parents),stage=stage,partition=row['partition'])),flush=True)
    with published_directory(args.output) as suite:
        releases={}
        for name,rows in wanted.items():
            cases=[]
            for row in rows:
                for original in cached[(row['stage'],row['parent_id'])]:
                    case=deepcopy(original)
                    case['sampling_component']=row['sampling_component']
                    cases.append(case)
            out=suite/name;out.mkdir()
            metadata=dict(protocol=PROTOCOL,engine='official',sources=sources,
                seed=policy['seed'],max_new_tokens=args.max_new_tokens,
                context_limit=args.context_limit,tokenizer=str(args.tokenizer),
                sampling_variant=name,sampling_policy=policy,
                population_sampling_sha256=sources[str(args.sampling_release/'manifest.json')],
                parent_budget=len(rows),
                response_match_policy=args.response_match_policy,
                response_conditioning_reserve_tokens=teacher_input_reserve(tokenizer,args.max_new_tokens),
                candidate_protocol=MIXED_SHORTLIST,
                heldout_exposure='same within-query reconstructed shortlist as fit; outcome-conditioned candidates; natural parent sampling only',
                history_policy='strictly prior facts, production Agent builders',model_calls=0,training_steps=0)
            releases[name]=write_context_release(out,cases,metadata,tokenizer,policy)
        write_json(suite/'manifest.json',dict(protocol='sampling-context-suite-v1',releases=releases,
            sampling_release=str(args.sampling_release),sampling_sha256=identity['sampling_sha256'],
            default_variant=sampling['default_variant'],identity=identity))
    print(json.dumps(dict(output=str(args.output),releases=releases),ensure_ascii=False))
