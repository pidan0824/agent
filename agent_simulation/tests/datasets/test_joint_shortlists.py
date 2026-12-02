from copy import deepcopy
import unittest
import torch
from agent_simulation.datasets.customer_candidate_sampling import SampledCandidateBuilder, EXPOSURE_SHORTLIST
from agent_simulation.tests.datasets.test_customer_sampling import request, pool


class JointShortlistTests(unittest.TestCase):
    def builder(self, products=None, history=None, **kwargs):
        p,h=pool()
        return SampledCandidateBuilder(p if products is None else products,h if history is None else history,None,
            candidate_protocol=EXPOSURE_SHORTLIST,min_history=0,methods=('random',),**kwargs)

    def test_all_seen_negatives_and_no_action_survive(self):
        p,h=pool();h.extend(dict(user_id=1,item_id=i,time_index=5) for i in range(10,22))
        b=self.builder(p,h,min_items=6,max_items=6)
        for target in (dict(clicked_item_ids=[],purchased_item_ids=[]),dict(clicked_item_ids=[10],purchased_item_ids=[])):
            raw=request(target);scene=b.build(raw)
            self.assertEqual(len(scene['candidate']['candidate_item_ids']),6)
            self.assertEqual(scene['request']['response_target'],target)

    def test_joint_click_buy_cold_current_prices_and_query_unchanged(self):
        raw=request(dict(clicked_item_ids=[10],purchased_item_ids=[11]));before=deepcopy(raw)
        raw['response_input']['displayed_items'][0]['price_raw']=50
        raw['response_input']['displayed_items'][1]['price_raw']=70
        scenes=self.builder(history=[],min_items=12,max_items=12).build_all(raw)
        self.assertEqual(len(scenes),1);child=scenes[0]['request']
        self.assertEqual(child['response_target'],raw['response_target'])
        self.assertEqual(child['query_input'],before['query_input'])
        self.assertEqual(child['response_input']['response_action_mode'],'multi_item')
        prices={p['item_id']:p['price_raw'] for p in child['response_input']['displayed_items']}
        self.assertEqual((prices[10],prices[11]),(50,70))
        self.assertEqual(scenes[0]['candidate']['prior_interactions'],0)

    def test_many_positives_not_lost_and_last_slot_available(self):
        raw=request(dict(clicked_item_ids=list(range(10,29)),purchased_item_ids=[29]))
        raw['response_input']['displayed_items']=[dict(item_id=i,item_title=str(i),price_raw=10) for i in range(10,40)]
        scene=self.builder(min_items=2,max_items=12).build(raw)
        self.assertEqual(len(scene['candidate']['candidate_item_ids']),21)
        self.assertEqual(scene['request']['response_target'],raw['response_target'])
        positions=[]
        for seed in range(32):
            scene=self.builder(seed=seed,min_items=2,max_items=2).build(request(dict(clicked_item_ids=[10],purchased_item_ids=[])))
            positions.append(scene['candidate']['candidate_item_ids'].index(10))
        self.assertEqual(set(positions),{0,1})

    def test_joint_frozen_loader_preserves_labels_prices_and_rejects_drift(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from agent_simulation.data.common import sha256
        from agent_simulation.datasets.customer_scenes import read_scenes, JOINT_SCHEMA
        raw=request();child=self.builder(min_items=4,max_items=4).build(raw)
        bundle=dict(request=raw,query_enabled=True,response_scenes=[child])
        with TemporaryDirectory() as folder:
            root=Path(folder)
            def save(value):
                (root/'scenes.jsonl').write_text(json.dumps(value)+'\n')
                (root/'manifest.json').write_text(json.dumps(dict(schema=JOINT_SCHEMA,
                    candidate_protocol_version=EXPOSURE_SHORTLIST,split='train',
                    scenes_sha256=sha256(root/'scenes.jsonl'))))
            save(bundle)
            loaded,_=read_scenes(root)
            self.assertEqual(loaded[100],json.loads(json.dumps(bundle)))
            for fault in ('labels','prices','order'):
                bad=deepcopy(bundle);r=bad['response_scenes'][0]['request']
                if fault=='labels':r['response_target']['purchased_item_ids']=[]
                elif fault=='prices':r['response_input']['displayed_items'][0]['price_raw']=1
                else:r['response_input']['displayed_items'].reverse()
                save(bad)
                with self.assertRaises(ValueError):read_scenes(root)

    def test_cf_cache_order_does_not_change_results(self):
        torch.set_num_threads(2)
        products=[dict(item_id=i,item_title=f'item{i}') for i in range(1,81)]
        history=[dict(user_id=u,item_id=i,time_index=1) for u in range(1,33) for i in range(1,65) if i%4==u%4]
        a=request(dict(clicked_item_ids=[10],purchased_item_ids=[]))
        a['response_input']['displayed_items']=[dict(item_id=i,item_title=f'item{i}') for i in range(10,65)]
        b=deepcopy(a);b['session_id']=101;b['response_input']['profile']['user_id']=99
        for protocol in ('legacy',EXPOSURE_SHORTLIST):
            opts=dict(candidate_protocol=protocol,methods=('collaborative',),seed=42,min_items=8,max_items=8,min_history=0,fit_cutoff=10)
            fresh=SampledCandidateBuilder(products,history,None,**opts)
            warm=SampledCandidateBuilder(products,history,None,**opts)
            warm.build(a)
            self.assertEqual(fresh.build(b),warm.build(b))

if __name__=='__main__':unittest.main()
