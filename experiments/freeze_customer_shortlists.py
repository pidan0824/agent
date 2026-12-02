"""Publish joint Customer shortlists from complete parents and prior-only cold coverage."""
import argparse
from collections import Counter, defaultdict
from contextlib import closing
import hashlib
import json
import math
from pathlib import Path

from agent_simulation.data.catalog import Catalog, DISPLAY_PRICE_SQL
from agent_simulation.data.common import require, rows, sha256
from agent_simulation.datasets.customer_candidate_sampling import MIXED_SHORTLIST
from agent_simulation.datasets.selection_policy import load_policy
from agent_simulation.datasets.customer_recall import DEFAULT_RECALL_POLICY, load_recall_policy
from agent_simulation.datasets.customer_scenes import DEFAULT_SHORTLIST_RELEASE, JOINT_SCHEMA, prepare_scenes, read_scenes


from agent_simulation.data.releases import write_json, write_rows, published_directory


def source_fingerprints(args, partitions):
    """Fingerprint only inputs consumed by this construction mode."""
    paths = [args.plan, args.policy, args.recall_policy, args.catalog / "manifest.json",
             Path("agent_simulation/datasets/customer_recall.py"),
             Path("agent_simulation/datasets/customer_candidate_sampling.py"),
             Path("agent_simulation/datasets/customer_scenes.py"), Path(__file__)]
    if args.base_release:
        paths.append(args.base_release / "report.json")
        paths.extend(args.base_release / part / name for part in partitions
                     for name in ("manifest.json", "scenes.jsonl"))
    else:
        paths.extend((args.source, args.selection))
    return {str(path): sha256(path) for path in paths}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=DEFAULT_SHORTLIST_RELEASE)
    p.add_argument('--catalog',type=Path,default=Path('data/kuaisearch/lite/source/catalog'))
    p.add_argument('--source',type=Path,default=Path('result/cot-sft-pilot-20261126/customer-context-cohorts-prepared/source-requests.partial.jsonl'))
    p.add_argument('--plan',type=Path,default=Path('result/cot-sft-pilot-20261126/customer-context-cohorts/protocol.json'))
    p.add_argument('--selection',type=Path,default=Path('result/lite-full-training-20261126/customer-scenes-evidence-100/selected.parquet'))
    p.add_argument('--policy',type=Path,default=Path('configs/cot_selection.json'))
    p.add_argument('--recall-policy',type=Path,default=DEFAULT_RECALL_POLICY)
    p.add_argument('--cold-fraction',type=float,help='Coverage target; defaults to configured Query cold fraction')
    p.add_argument('--base-release',type=Path,help='Rebuild the exact parent membership from a previous frozen release')
    p.add_argument('--seed',type=int,default=42)
    args=p.parse_args()
    require(not args.output.exists(),'Use a new immutable release directory')
    plan=json.loads(args.plan.read_text())
    policy=load_policy(args.policy)
    recall_policy=load_recall_policy(args.recall_policy)
    shares=policy['stages']['query']['scenes']
    fraction=shares['cold']/sum(shares.values()) if args.cold_fraction is None else args.cold_fraction
    require(0<=fraction<1,'Cold coverage must be in [0,1)')
    if args.base_release:
        requests, membership = [], {}
        for part in plan['time_intervals_inclusive']:
            bundles, previous = read_scenes(args.base_release/part, split='train')
            require(previous['dataset_manifest_sha256']==plan['dataset_manifest_sha256'], 'Base label release differs')
            for sid,bundle in bundles.items():
                require(sid not in membership, 'Base partitions overlap')
                requests.append(bundle['request']);membership[sid]=part
        coverage=json.loads((args.base_release/'report.json').read_text())['cold_coverage']
    else:
        requests=[json.loads(line) for line in args.source.read_text().splitlines() if line.strip()]
        membership={r['session_id']:r['partition'] for r in plan['parent_plan']}
        require(len(requests)==len(membership) and {r['session_id'] for r in requests}==membership.keys(),'Incomplete parent source')
        coverage=[]
    sources=source_fingerprints(args, plan["time_intervals_inclusive"])
    source_parent_count=len(requests)
    with closing(Catalog(args.catalog)) as cat:
        if not args.base_release:
            pool=rows(cat.connection,'SELECT * FROM read_parquet(?) WHERE prior_requests=0',[str(args.selection)])
            for partition,(start,end) in plan['time_intervals_inclusive'].items():
                count=sum(v==partition for v in membership.values())
                wanted=math.ceil(count*fraction/(1-fraction))
                strata=defaultdict(list)
                for row in pool:
                    if start<=row['history_cutoff_exclusive']<=end and row['session_id'] not in membership:
                        strata[row['behavior']].append(row)
                for group in strata.values():
                    group.sort(key=lambda r:hashlib.sha256(f"{args.seed}:{r['session_id']}:cold".encode()).digest())
                picked=[]
                while len(picked)<wanted and any(strata.values()):
                    for key in sorted(strata):
                        if strata[key] and len(picked)<wanted:
                            picked.append(strata[key].pop(0))
                for row in picked:
                    raw=cat.request(row['session_id'],all_prior=True)
                    require(raw['assigned_split']=='train' and not raw['response_input']['short_term_memory']['search_history'], 'Cold request has event history')
                    requests.append(raw);membership[raw['session_id']]=partition
                coverage.append(dict(partition=partition,original_parents=count,cold_requested=wanted,cold_added=len(picked)))
        ids=[r['session_id'] for r in requests]
        quotes=rows(cat.connection,f'''SELECT session_id,time_index,item_id,{DISPLAY_PRICE_SQL} AS price_raw
            FROM ranking_observations o WHERE source_split='train' AND session_id IN (SELECT unnest(?::BIGINT[]))''',[ids])
        prices={(r['session_id'],r['time_index'],r['item_id']):r['price_raw'] for r in quotes}
        for raw in requests:
            inp=raw['response_input'];cutoff=inp['history_cutoff_exclusive']
            for product in inp['displayed_items']:
                product['price_raw']=prices[(raw['session_id'],cutoff,product['item_id'])]
        print(json.dumps({'parents':len(requests),'cold_coverage':coverage}),flush=True)
        from agent_simulation.agents.retrieval.bge_encoder import bge_encoder
        encoder,_=bge_encoder(Path('models/bge-small-zh-v1.5'),device='cpu')
        scenes,skipped=prepare_scenes(cat,requests,encoder,seed=args.seed,min_history=0,candidate_protocol=MIXED_SHORTLIST,recall_policy=recall_policy)
        require(not skipped and all(len(b['response_scenes'])==1 for b in scenes),'Unexpected construction loss; inspect before publishing')
        # Validate every recorded candidate against its actual exposure, not only tests.
        price_count=0
        for bundle in scenes:
            raw=bundle['request'];child=bundle['response_scenes'][0];inp=child['request']['response_input']
            require(child['request']['response_target']==raw['response_target'],'Action lost')
            for product in inp['displayed_items']:
                require(product['price_raw']==prices[(raw['session_id'],inp['history_cutoff_exclusive'],product['item_id'])],'Current price differs')
                price_count+=1
    with published_directory(args.output) as release:
        provenance=json.loads(Path('agent_simulation/vendor/usermirrorer/PROVENANCE.json').read_text())
        report={}
        for partition in plan['time_intervals_inclusive']:
            selected=[b for b in scenes if membership[b['request']['session_id']]==partition]
            out=release/partition;out.mkdir()
            write_rows(out/'scenes.jsonl',selected)
            manifest=dict(schema=JOINT_SCHEMA,candidate_protocol_version=MIXED_SHORTLIST,recall_policy=recall_policy,candidate_deduplication=None,
                split='train',partition=partition,dataset_manifest_sha256=plan['dataset_manifest_sha256'],
                catalog_manifest_sha256=sha256(args.catalog/'manifest.json'),scenes_sha256=sha256(out/'scenes.jsonl'),
                prepared=len(selected),query_scenes=len(selected),response_scenes=len(selected),skipped=0,
                min_history=0,min_items=2,max_items=12,seed=args.seed,
                collaborative_fit_cutoff_exclusive=min(r['response_input']['history_cutoff_exclusive'] for r in requests),
                price_policy='Current request exposure prices for all candidates',
                length_policy='Retain all positives and at least one available negative; target range 2..12',
                scope='Outcome-conditioned training shortlists; not full-exposure evaluation',
                author_provenance=provenance,sources=sources)
            write_json(out/'manifest.json',manifest)
            loaded,_=read_scenes(out,split='train');require(len(loaded)==len(selected),'Frozen reload differs')
            count=Counter();lengths=Counter();behaviors=Counter()
            for bundle in selected:
                raw=bundle['request'];child=bundle['response_scenes'][0];m=child['candidate'];target=raw['response_target']
                positive=set(target['clicked_item_ids']+target['purchased_item_ids']);ids=m['candidate_item_ids'];lengths[len(ids)]+=1
                behavior='click_purchase' if target['clicked_item_ids'] and target['purchased_item_ids'] else 'click_only' if target['clicked_item_ids'] else 'purchase_only' if target['purchased_item_ids'] else 'no_action'
                behaviors[behavior]+=1;count['parents']+=1;count['positive_lists']+=bool(positive)
                count['positive_at_last']+=bool(positive and ids[-1] in positive)
                count['multi_positive']+=len(positive)>1
                count['different_click_buy']+=bool(target['clicked_item_ids'] and target['purchased_item_ids'] and set(target['clicked_item_ids'])!=set(target['purchased_item_ids']))
                count['cold_no_event_history']+=not raw['response_input']['short_term_memory']['search_history']
                count['over_12_preserve_action']+=len(ids)>12
                if len(ids)==2 and len(positive)==1:
                    count['two_item_single_positive']+=1;count['two_item_positive_first']+=ids[0] in positive
                hist={p['item_id'] for e in raw['response_input']['short_term_memory']['search_history'] for field in ('clicked_items','purchased_items') for p in e[field]}
                count['seen_negative_lists']+=bool((set(ids)-positive)&hist)
            report[partition]=dict(counts=count,lengths=lengths,behaviors=behaviors)
        report.update(cold_coverage=coverage,current_price_checks=price_count,skipped=skipped,
            original_parents_preserved=source_parent_count,total_parents=len(scenes),sources=sources,
            base_release=str(args.base_release) if args.base_release else None,
            notes='Base-release rebuild preserves every parent and partition; fresh construction adds configured cold coverage. No length/quality/history filtering at freeze time.')
        write_json(release/'report.json',report)
        write_json(release/'manifest.json',dict(schema='customer-shortlist-release-v2',candidate_protocol_version=MIXED_SHORTLIST,recall_policy=recall_policy,
            partitions={p:sha256(release/p/'manifest.json') for p in plan['time_intervals_inclusive']},
            sources=sources,cold_fraction=fraction,seed=args.seed,report_sha256=sha256(release/'report.json')))
    print(json.dumps(report,ensure_ascii=False),flush=True)

if __name__=='__main__':
    main()
