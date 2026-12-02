"""Decision-information screening keeps valid sparse contexts and never reads labels."""
import json
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from agent_simulation.datasets.cot_selection import decision_information,describe
from agent_simulation.datasets.selection_policy import load_policy
from agent_simulation.tests.datasets.test_cot_selection import case
from agent_simulation.tests.fixtures import TokenizerFixture
from experiments.shared_context import write_context_release

class InformationTests(unittest.TestCase):
    def test_response_without_history_single_or_identical_candidates_is_usable(self):
        for prices in ((10,),(10,10)):
            c=case(1,prices=prices)
            self.assertTrue(describe(c)['decision_information']['usable'])
        a=case(1);b=deepcopy(a);b['target']={'clicked_item_ids':[1,2],'purchased_item_ids':[2]}
        self.assertEqual(describe(a)['decision_information'],describe(b)['decision_information'])

    def test_missing_topic_or_product_semantics_is_rejected(self):
        self.assertFalse(decision_information('query',{'profile':{'age_bucket':'30+'},
            'behavioral_summary':{'recent_clicked_item_ids':[1]}})['usable'])
        self.assertFalse(decision_information('response',{'query':'茶',
            'displayed_items':[{'item_id':1,'brand_name':'无品牌','price_raw':10}]})['usable'])
        self.assertFalse(decision_information('response',{'displayed_items':[{'item_title':'茶'}]})['usable'])

    def test_background_category_is_enough_for_query_without_search_history(self):
        self.assertTrue(decision_information('query',{'behavioral_summary':{
            'item_details':[{'category_level3_name':'跑步鞋'}]}})['usable'])

    def test_seller_own_quote_is_enough_without_competitor_or_price_change(self):
        v={'current_state':{'products':[{'item_id':1,'product':{'item_title':'拖鞋'},
            'last_observed_quote':{'price_raw':99}}]}}
        self.assertTrue(decision_information('seller',v)['usable'])
        v['current_state']['products'][0]['last_observed_quote']['price_raw']=None
        self.assertEqual(decision_information('seller',v)['reasons'],['missing_price_anchor'])

    def test_fit_filters_whole_parent_dev_keeps_same_sparse_context(self):
        a=case(1);a['partition']='fit'
        b=case(2,parent=1);b['partition']='fit'
        c=case(3,stage='query');c['partition']='dev'
        d=case(4);d['partition']='fit'
        descriptions=[{'scene':'no_action','decision_information':{'usable':True,'reasons':[]}},
                      {'scene':'no_action','decision_information':{'usable':False,'reasons':['missing_candidate_description']}},
                      {'scene':'cold','decision_information':{'usable':False,'reasons':['missing_search_topic_evidence']}},
                      {'scene':'no_action','decision_information':{'usable':True,'reasons':[]}}]
        policy=load_policy()
        with TemporaryDirectory() as directory,patch('experiments.shared_context.describe',side_effect=descriptions),patch(
            'experiments.shared_context.request_for',side_effect=lambda c,mode:c['student_request']):
            out=Path(directory)
            summary=write_context_release(out,[a,b,c,d],{'context_limit':32768,'max_new_tokens':512},TokenizerFixture(),policy)
            self.assertEqual(summary['rejected_parents'],1)
            kept=[json.loads(line) for line in (out/'cases.jsonl').read_text().splitlines()]
            self.assertEqual([r['case_id'] for r in kept],['3','4'])
            self.assertEqual(len((out/'rejected-cases.jsonl').read_text().splitlines()),2)
            self.assertEqual(json.loads((out/'selection-report.json').read_text())['rejection_reasons'],
                             {'missing_candidate_description':1})

    def test_filter_can_be_disabled(self):
        c=case(1,stage='query');policy=load_policy();policy['decision_information_filter']=False
        with TemporaryDirectory() as directory,patch('experiments.shared_context.request_for',side_effect=lambda c,mode:c['student_request']):
            summary=write_context_release(Path(directory),[c],{'context_limit':32768,'max_new_tokens':512},TokenizerFixture(),policy)
            self.assertEqual(summary['parents'],1)
            self.assertEqual(summary['rejected_parents'],0)
