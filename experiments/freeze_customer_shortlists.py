"""Rebuild an explicitly named frozen shortlist release without resampling parents.

New formal training parents are selected by experiments.cot_selection and frozen
by star_curation prepare. This command only changes recall for an existing cohort.
"""
import argparse
from contextlib import closing
from pathlib import Path
from agent_simulation.data.catalog import Catalog
from agent_simulation.data.common import require,sha256
from agent_simulation.data.releases import published_directory,write_json,write_rows
from agent_simulation.datasets.customer_scenes import read_scenes,prepare_scenes
from agent_simulation.datasets.customer_candidate_sampling import MIXED_SHORTLIST
from agent_simulation.datasets.customer_recall import DEFAULT_RECALL_POLICY,load_recall_policy

def source_fingerprints(args,partitions):
    require(args.base_release is not None,'Rebuilding requires an explicit base release')
    paths=[args.recall_policy,args.catalog/'manifest.json',Path(__file__),
           Path('agent_simulation/datasets/customer_scenes.py'),
           Path('agent_simulation/datasets/customer_candidate_sampling.py'),
           args.base_release/'manifest.json']
    paths.extend(args.base_release/part/name for part in partitions for name in ('manifest.json','scenes.jsonl'))
    return {str(p):sha256(p) for p in paths}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base-release',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--catalog',type=Path,default=Path('data/kuaisearch/lite/source/catalog'))
    p.add_argument('--recall-policy',type=Path,default=DEFAULT_RECALL_POLICY)
    p.add_argument('--seed',type=int,default=42)
    args=p.parse_args()
    parts=[part for part in ('fit','dev','audit') if (args.base_release/part/'scenes.jsonl').exists()]
    require(parts,'Base release has no frozen Customer scenes')
    requests=[];membership={};manifests={}
    for part in parts:
        bundles,manifests[part]=read_scenes(args.base_release/part,split='train')
        for sid,bundle in bundles.items():
            require(sid not in membership,'Base partitions overlap')
            requests.append(bundle['request']);membership[sid]=part
    sources=source_fingerprints(args,parts)
    recall=load_recall_policy(args.recall_policy)
    from agent_simulation.agents.retrieval.bge_encoder import bge_encoder
    encoder,_=bge_encoder(Path('models/bge-small-zh-v1.5'),device='cpu')
    with closing(Catalog(args.catalog)) as cat:
        scenes,skipped=prepare_scenes(cat,requests,encoder,seed=args.seed,min_history=0,
                                     candidate_protocol=MIXED_SHORTLIST,recall_policy=recall)
    require(not skipped and len(scenes)==len(requests),'Rebuild lost existing parents')
    with published_directory(args.output) as out:
        report={}
        for part in parts:
            selected=[b for b in scenes if membership[b['request']['session_id']]==part]
            target=out/part;target.mkdir()
            write_rows(target/'scenes.jsonl',selected)
            manifest={**manifests[part], 'candidate_protocol_version':MIXED_SHORTLIST,
                      'recall_policy':recall,'sources':sources,'seed':args.seed,'min_history':0,
                      'scenes_sha256':sha256(target/'scenes.jsonl'),
                      'scope':'Explicit fixed-parent shortlist rebuild; not natural full-exposure evaluation'}
            write_json(target/'manifest.json',manifest)
            read_scenes(target,split='train')
            report[part]=dict(parents=len(selected),candidate_items=sum(
                len(b['response_scenes'][0]['candidate']['candidate_item_ids']) for b in selected))
        write_json(out/'report.json',dict(partitions=report,sources=sources,parent_membership_unchanged=True))
        write_json(out/'manifest.json',dict(schema='customer-shortlist-release-v2',
            base_release=str(args.base_release),sources=sources,report_sha256=sha256(out/'report.json')))
    print(args.output)

if __name__=='__main__':main()
