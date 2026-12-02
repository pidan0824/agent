from copy import deepcopy
from unittest.mock import patch
import unittest
import numpy as np
import torch

from agent_simulation.datasets.customer_candidate_sampling import SampledCandidateBuilder, QUERY_SHORTLIST
from agent_simulation.tests.datasets.test_customer_sampling import request, pool
from agent_simulation.agents.context.customer_evidence import response_evidence
from agent_simulation.agents.context.requests import freeze_request, evidence_references
from agent_simulation.agents.prompts.customer import decode_input


class Encoder:
    identity='query-history-test'
    def __init__(self):self.queries=[]
    def encode_many(self,texts,**kwargs):
        if kwargs.get('query'):
            self.queries.extend(texts)
            return [np.array([1.,0.]) for text in texts]
        return [np.array([0.,1.]) if text.startswith('item10 ') else np.array([1.,0.]) for text in texts]


class QueryHistoryShortlistTests(unittest.TestCase):
    def test_query_used_despite_prior_anchor_and_relevance_independent_of_label(self):
        products,history=pool();history.append(dict(user_id=1,item_id=10,time_index=4))
        encoder=Encoder()
        builder=SampledCandidateBuilder(products,history,encoder,methods=('content',),
            candidate_protocol=QUERY_SHORTLIST,min_history=0,min_items=2,max_items=2)
        scores=[]
        from agent_simulation.vendor.usermirrorer import sampler
        original=sampler.topk_sampling
        def capture(values,n):scores.append(values.clone());return original(values,n)
        with patch('agent_simulation.datasets.customer_candidate_sampling.original.topk_sampling',side_effect=capture):
            first=builder.build(request(dict(clicked_item_ids=[10],purchased_item_ids=[])))
            second=builder.build(request(dict(clicked_item_ids=[11],purchased_item_ids=[])))
        self.assertEqual(encoder.queries,['item10','item10'])
        torch.testing.assert_close(scores[0],scores[1])
        self.assertGreater(scores[0][0,1].item(),scores[0][0,0].item())
        self.assertEqual(first['request']['response_input']['candidate_view'],
                         dict(kind='sampled_recorded_exposures',source_item_count=12))
        self.assertEqual(second['request']['response_target']['clicked_item_ids'],[11])

    def test_trace_keeps_omitted_topics_full_counts_unknowns_and_separate_clocks(self):
        events=[dict(time_index=1,query='牛仔裤',clicked_items=[dict(item_id=i) for i in range(10)],purchased_items=[]),
            dict(time_index=2,query='腰带'),
            dict(settled_step=1,query='帽子',clicked_items=[],purchased_items=[]),
            dict(settled_step=2,query='外套',clicked_items=[],purchased_items=[])]
        state=dict(query='板鞋',displayed_items=[dict(item_id=99,item_title='板鞋')],
            short_term_memory=dict(search_history=events))
        original=deepcopy(state);view=response_evidence(deepcopy(state));trace=view['short_term_memory']['query_trace']
        self.assertEqual([r['query'] for r in trace],['牛仔裤','腰带','帽子','外套'])
        self.assertEqual(trace[0]['clicked_count'],10)
        self.assertIsNone(trace[1]['clicked_count'])
        self.assertEqual([r['clock'] for r in trace],['observed_time_index']*2+['settled_step']*2)
        self.assertEqual(state,original)

    def test_direct_and_cot_share_trace_and_sample_scope_and_refs(self):
        raw=request();state=raw['response_input'];state['behavioral_summary']=None
        state['candidate_view']=dict(kind='sampled_recorded_exposures',source_item_count=100)
        state['short_term_memory']['search_history']=[dict(time_index=i,query=q,clicked_items=[],purchased_items=[])
            for i,q in enumerate(('牛仔裤','腰带','帽子','外套'),1)]
        direct=freeze_request(state,stage='response');cot=freeze_request(state,stage='response',style='cot')
        self.assertEqual(direct['messages'][1],cot['messages'][1])
        view=decode_input(direct['messages'][1]['content'])
        self.assertEqual(view['candidate_view'],state['candidate_view'])
        self.assertEqual(len(view['short_term_memory']['query_trace']),4)
        self.assertIn('short_term_memory/query_trace',evidence_references(cot['messages'],'response'))
        self.assertNotIn('source_response_target',view)
        self.assertNotIn('candidate_sampling',view)

if __name__=='__main__':unittest.main()
