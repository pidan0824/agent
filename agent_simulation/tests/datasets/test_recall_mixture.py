from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from agent_simulation.datasets.customer_recall import load_recall_policy, validate_recall_policy, merge_recall
from agent_simulation.datasets.customer_candidate_sampling import SampledCandidateBuilder, MIXED_SHORTLIST
from agent_simulation.tests.datasets.test_customer_sampling import request, pool
from agent_simulation.tests.datasets.test_query_history_shortlists import Encoder


class RecallMixtureTests(unittest.TestCase):
    def test_config_validates_and_normalizes(self):
        normalized=validate_recall_policy({'route_weights':dict(content=7,random=1.5,collaborative=1.5)})
        self.assertEqual(normalized,load_recall_policy())
        for bad in ({}, {'route_weights':dict(content=1)},
            {'route_weights':dict(content=0,random=0,collaborative=0)},
            *({'route_weights':dict(content=v,random=1,collaborative=1)} for v in (-1,True,float('nan'),float('inf')))):
            with self.assertRaises(ValueError):validate_recall_policy(bad)

    def test_mixture_controls_unique_slots_and_preserves_rank_order(self):
        rankings=dict(content=list(range(100)),random=list(range(100,200)),collaborative=list(range(200,300)))
        weights=load_recall_policy()['route_weights']
        ids,trace=merge_recall(rankings,weights,count=100,seed='fixed')
        self.assertEqual(Counter(x['route'] for x in trace),dict(content=70,random=15,collaborative=15))
        for route in rankings:self.assertEqual([x['item_id'] for x in trace if x['route']==route],rankings[route][:sum(x['route']==route for x in trace)])
        self.assertEqual((ids,trace),merge_recall(dict(reversed(list(rankings.items()))),weights,count=100,seed='fixed'))
        self.assertEqual(merge_recall(rankings,weights,count=3,seed='fixed')[1][:2],trace[:2])

    def test_overlaps_exhaustion_and_disabled_routes_do_not_lose_slots(self):
        rankings=dict(content=[1,1,2],random=[1,3,4],collaborative=[5,6])
        ids,trace=merge_recall(rankings,dict(content=.7,random=.3,collaborative=0),count=9,seed='fixed')
        self.assertEqual(set(ids),{1,2,3,4});self.assertEqual(len(ids),4)
        self.assertNotIn('collaborative',{x['route'] for x in trace})
        self.assertEqual(merge_recall(rankings,dict(content=0,random=0,collaborative=1),count=2,seed=0)[0],[5,6])

    def test_builder_preserves_full_actions_exposure_prices_and_skips_disabled_scoring(self):
        products,history=pool();raw=request(dict(clicked_item_ids=[10],purchased_item_ids=[11]))
        raw['response_input']['displayed_items'][0]['price_raw']=99
        before=deepcopy(raw)
        policy={'route_weights':dict(content=1,random=0,collaborative=0)}
        builder=SampledCandidateBuilder(products,history,Encoder(),candidate_protocol=MIXED_SHORTLIST,
            min_history=0,min_items=4,max_items=4,recall_policy=policy)
        with patch('agent_simulation.datasets.customer_candidate_sampling.original.random_scoring',side_effect=AssertionError),patch('agent_simulation.datasets.customer_candidate_sampling.original.get_spectral_info',side_effect=AssertionError):
            scene=builder.build(raw)
        self.assertEqual(raw,before);self.assertEqual(scene['request']['response_target'],raw['response_target'])
        self.assertEqual(scene['request']['query_input'],raw['query_input'])
        items=scene['request']['response_input']['displayed_items']
        self.assertTrue({p['item_id'] for p in items}<={p['item_id'] for p in raw['response_input']['displayed_items']})
        self.assertEqual(next(p['price_raw'] for p in items if p['item_id']==10),99)
        mix=scene['candidate']['recall_mixture'];self.assertEqual(len(mix['selected_negatives']),2)
        self.assertEqual({p['route'] for p in mix['selected_negatives']},{'content'})
        self.assertNotIn('recall_mixture',scene['request']['response_input'])
        self.assertEqual(scene,builder.build(raw))

    def test_no_action_singleton_and_many_positives_are_retained(self):
        products,history=pool()
        builder=SampledCandidateBuilder(products,[],Encoder(),candidate_protocol=MIXED_SHORTLIST,
            min_history=0,min_items=2,max_items=2,recall_policy={'route_weights':dict(content=1,random=0,collaborative=0)})
        for target,items in [(dict(clicked_item_ids=[],purchased_item_ids=[]),[10]),
                             (dict(clicked_item_ids=list(range(10,20)),purchased_item_ids=[20]),list(range(10,22)))]:
            raw=request(target);raw['response_input']['displayed_items']=[dict(item_id=i,item_title=f'item{i}',price_raw=10) for i in items]
            scene=builder.build(raw)
            self.assertEqual(scene['request']['response_target'],target)
            self.assertEqual(len(scene['candidate']['candidate_item_ids']),len(items))

    def test_frozen_reader_rejects_invalid_attribution(self):
        from agent_simulation.data.common import sha256
        from agent_simulation.datasets.customer_scenes import read_scenes, JOINT_SCHEMA
        products,history=pool();raw=request()
        child=SampledCandidateBuilder(products,history,Encoder(),candidate_protocol=MIXED_SHORTLIST,min_history=0).build(raw)
        bundle=dict(request=raw,query_enabled=True,response_scenes=[child])
        with TemporaryDirectory() as folder:
            root=Path(folder)
            def save():
                (root/'scenes.jsonl').write_text(json.dumps(bundle)+'\n')
                (root/'manifest.json').write_text(json.dumps(dict(schema=JOINT_SCHEMA,candidate_protocol_version=MIXED_SHORTLIST,split='train',scenes_sha256=sha256(root/'scenes.jsonl'))))
            save();self.assertEqual(len(read_scenes(root)[0]),1)
            child['candidate']['recall_mixture']['selected_negatives'][0]['item_id']=999
            save()
            with self.assertRaises(ValueError):read_scenes(root)

if __name__=='__main__':unittest.main()
