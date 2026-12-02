"""Cross-entry contracts: final facts, task scope and teacher-only conditioning."""

from copy import deepcopy
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from agent_simulation.agents.base import BaseAgent
from agent_simulation.agents.context import customer_messages, pricing_messages
from agent_simulation.agents.context.requests import freeze_request, with_rationale, context_digest
from agent_simulation.agents.context.shopping import context
from agent_simulation.agents.context.customer_evidence import query_match
from agent_simulation.agents.prompts.customer import decode_input
from agent_simulation.agents.schemas import validate_arguments
from agent_simulation.evaluation.shared_context import bind_case, rebuild
from agent_simulation.evaluation.star_curation import request_for, export_rows
from agent_simulation.tests.fixtures import TokenizerFixture
from agent_simulation.tests.seller_context_fixture import seller_state


def customer_state():
    products = [{'item_id': 1, 'item_title': '真皮板鞋', 'price_raw': 7900,
                 'category_level3_id': 3, 'category_level3_name': '板鞋'}]
    history = [{'session_id': t, 'time_index': t, 'query': '真皮板鞋' if t == 1 else '玉米',
                'clicked_items': products if t == 1 else [], 'purchased_items': []}
               for t in range(1, 15)]
    state = context({'user_id': 7}, history, cutoff=15, history_query='真皮板鞋',
                    history_products=products, history_embedder=None)
    return {**state, 'query': '真皮板鞋', 'displayed_items': products, 'response_action_mode': 'single_item'}


class SharedContextTests(unittest.TestCase):
    def test_customer_runtime_sft_teacher_share_exact_final_facts(self):
        state = customer_state()
        original = deepcopy(state)
        target = {'clicked_item_ids': [1], 'purchased_item_ids': []}
        sft = customer_messages(state, target, response=True)
        direct = freeze_request(state, stage='response')
        cot = with_rationale(direct, 'response')
        self.assertEqual(sft[1], direct['messages'][1])
        self.assertEqual(direct['messages'][1], cot['messages'][1])
        self.assertEqual(context_digest(cot['messages']), direct['context_sha256'])
        self.assertEqual(state, original)
        view = decode_input(cot['messages'][1]['content'])
        self.assertTrue(view['candidate_comparison']['items'][0]['recorded_same_item_click'])
        self.assertEqual(view['retrieved_context']['history']['segments'][0]['records'][0]['query'], '真皮板鞋')
        agent = object.__new__(BaseAgent)
        agent.model = SimpleNamespace(max_new_tokens=768)
        agent.tokenizer, agent.response_style = TokenizerFixture(), 'cot'
        from agent_simulation.inference.requests import prepare_request
        with patch('agent_simulation.agents.decisions.prepare_request', wraps=prepare_request) as prepare:
            runtime, _ = agent.prepare_request(direct['messages'], [], 'response', role='customer',
                                               displayed_ids=[1], response_action_mode='single_item')
        self.assertEqual(prepare.call_count, 1)
        self.assertEqual(runtime['messages'], cot['messages'])
        self.assertEqual(runtime['json_schema'], cot['final_schema'])
        from experiments.cot_sft_pilot import decision_request
        case = bind_case(dict(role='customer', stage='response', target=target), direct)
        self.assertEqual(decision_request(case, 'concise'), cot)
        self.assertEqual(decision_request(case, 'direct'), direct)

    def test_missing_relevant_history_allows_empty_knowledge_with_valid_action(self):
        request = with_rationale(freeze_request(customer_state(), stage='response'), 'response')
        value = {'action': {'clicked_item_ids': [], 'purchased_item_ids': [1]},
                 'rationale': {'stimulus': '当前需要板鞋', 'knowledge': '',
                               'evaluation': '真皮款匹配需求，选择购买',
                               'evidence_refs': {'stimulus': ['query'], 'knowledge': [],
                                                 'evaluation': ['item:1']}}}
        validate_arguments(value, request['final_schema'])
        invalid = deepcopy(value)
        invalid['rationale']['evaluation'] = ''
        with self.assertRaises(ValueError):
            validate_arguments(invalid, request['final_schema'])
        invalid = deepcopy(value)
        invalid['action']['purchased_item_ids'] = [999]
        with self.assertRaises(ValueError):
            validate_arguments(invalid, request['final_schema'])

    def test_query_is_independent_of_current_query_and_candidates(self):
        state = customer_state()
        state.pop('query'); state.pop('displayed_items'); state.pop('response_action_mode')
        query = freeze_request(state, stage='query')
        facts = decode_input(query['messages'][1]['content'])
        self.assertNotIn('query', facts)
        self.assertNotIn('displayed_items', facts)
        self.assertNotIn('candidate_comparison', facts)
        self.assertEqual(query['messages'][1], with_rationale(query, 'query')['messages'][1])
        self.assertFalse(query_match('水龙头万向转换头', '电源转换插头'))
        from experiments.cot_sft_pilot import decision_request
        case = bind_case(dict(case_id='query:fixture', role='customer', stage='query',
            target={'query':'板鞋'}, source_split='train', partition='fit'), query)
        self.assertIn('rationale', decision_request(case, 'concise')['final_schema']['properties'])
        self.assertEqual(decision_request(case, 'direct'), query)
        teacher = request_for(case, 'answer_conditioned')
        self.assertIn('关键词', teacher['messages'][-1]['content'])
        self.assertNotIn('候选', teacher['messages'][-1]['content'])
        rationale = dict(stimulus='近期搜索鞋子', knowledge='有相关点击', evaluation='继续搜索板鞋',
            evidence_refs={'stimulus':['short_term_memory'], 'knowledge':['short_term_memory'], 'evaluation':[]})
        def record(mode, target):
            return dict(case_id=case['case_id'], generation_mode=mode, sample_index=0,
                messages=request_for(case,mode)['messages']+[{'role':'assistant',
                    'content':json.dumps({'rationale':rationale,'action':{'query':target}},ensure_ascii=False)}])
        exported = export_rows([case],[record('blind','帆布鞋'), record('answer_conditioned','板鞋')],k=1)
        row = exported['sft_answer_conditioned'][0]
        self.assertEqual(row['stage'],'query')
        self.assertEqual(row['messages'][:-1],case['student_request']['messages'])


    def test_seller_sft_and_teacher_share_market_scope_and_private_feedback(self):
        from agent_simulation.agents.context import seller_decision_messages
        state = seller_state()
        direct = freeze_request(state, stage='seller')
        self.assertEqual(direct['messages'][1], pricing_messages(state)[1])
        self.assertEqual(direct['messages'][1], seller_decision_messages(state)[1])
        self.assertEqual(direct['messages'][1], with_rationale(direct, 'seller')['messages'][1])

    def test_runtime_records_rationale_but_submits_only_action(self):
        import asyncio
        from agent_simulation.tests.fixtures import ScriptedModel, answer
        direct = freeze_request(customer_state(), stage='response')
        action = {'clicked_item_ids': [1], 'purchased_item_ids': []}
        value = {'action': action, 'rationale': dict(stimulus='板鞋', knowledge='曾点击', evaluation='可能点击',
            evidence_refs={'stimulus':['query'], 'knowledge':['item:1'], 'evaluation':[]})}
        agent = object.__new__(BaseAgent)
        agent.model, agent.tokenizer = ScriptedModel([answer(value)]), TokenizerFixture()
        agent.response_style, agent.runtime = 'cot', SimpleNamespace(revision=0)
        run = {'id':'fixture', 'role':'customer', 'model_calls':[]}
        reply = asyncio.run(agent._complete(run, direct['messages'], [], 'response', displayed_ids=[1],
                                            response_action_mode='single_item'))
        self.assertEqual(json.loads(reply['content']), action)
        self.assertEqual(json.loads(run['model_calls'][0]['response']['content']), value)

    def test_response_focus_preserves_snapshot_counts_and_drops_weak_history(self):
        product = dict(item_id=1, item_title='网纱防晒手套', category_level3_name='手套')
        observed = [dict(time_index=i, query='医用丁腈手套', clicked_items=[
            dict(item_id=100+i, item_title='医用手套', category_level3_name='手套')], purchased_items=[])
            for i in range(1, 15)]
        observed[0] = dict(time_index=1, query='网纱防晒手套', clicked_items=[product], purchased_items=[])
        snapshot = dict(observed_time_index=14, statistics_30d={'orders': 9},
            recent_clicked_item_ids=[1, 1, 2, 3], recent_purchased_item_ids=[1, 3],
            item_details=[product, dict(item_id=2, item_title='电饭煲', category_level3_name='厨电'),
                          dict(item_id=3, item_title='衬衫', category_level3_name='女装')])
        state = context({}, observed, cutoff=15, history_query='网纱防晒手套',
                        history_products=[product], behavioral_summary=snapshot, history_embedder=None)
        state.update(query='网纱防晒手套', displayed_items=[product])
        facts = decode_input(freeze_request(state, stage='response')['messages'][1]['content'])
        self.assertEqual(list(facts)[:2], ['query', 'displayed_items'])
        background = facts['behavioral_summary']
        self.assertEqual(background['statistics_30d'], snapshot['statistics_30d'])
        self.assertEqual([p['item_id'] for p in background['related_items']], [1])
        self.assertEqual(background['related_items'][0]['click_occurrences'], 2)
        self.assertEqual(background['other_activity']['click_occurrences'], 2)
        self.assertEqual(background['other_activity']['purchase_occurrences'], 1)
        older = facts['retrieved_context']['history']['segments']
        self.assertEqual([e['query'] for segment in older for e in segment['records']], ['网纱防晒手套'])
        self.assertEqual(len(facts['short_term_memory']['search_history']), 2)
        self.assertEqual(state['behavioral_summary'], snapshot)

    def test_single_and_multi_action_modes_are_explicit(self):
        state = customer_state()
        state['displayed_items'].append({'item_id': 2, 'item_title': '帆布鞋', 'price_raw': 1990})
        action = {'clicked_item_ids': [1], 'purchased_item_ids': [2]}
        single = freeze_request(state, stage='response')
        with self.assertRaises(ValueError):
            validate_arguments(action, single['final_schema'])
        multi = freeze_request({**state, 'response_action_mode': 'multi_item'}, stage='response')
        validate_arguments(action, multi['final_schema'])

    def test_shop_activity_excludes_target_future_and_missing_previous_quote(self):
        import duckdb
        from agent_simulation.agents.context.shop_activity import shop_activity
        with duckdb.connect() as con:
            con.execute('CREATE TABLE history(item_id INT,seller_id INT,time_index INT,price_raw DOUBLE,price_status VARCHAR)')
            con.executemany('INSERT INTO history VALUES (?,?,?,?,?)', [
                (1,10,1,100,'observed'), (1,10,2,500,'observed'),
                (2,10,1,200,'observed'), (2,10,3,220,'observed'),
                (2,10,5,20,'observed'), (3,10,3,70,'observed'),
                (4,11,1,90,'observed'), (4,11,3,100,'observed')])
            data = SimpleNamespace(connection=con, decision_cached=lambda key, read: read())
            with patch('agent_simulation.agents.context.shop_activity.business_relation', return_value='history'):
                value = shop_activity(data, 10, 5, [1])[1]
            self.assertEqual(value['denominator_known_previous_quote'], 1)
            self.assertEqual(value['missing_previous_quote_products'], 1)
            self.assertEqual((value['up_products'], value['down_products']), (1, 0))
            self.assertEqual(value['window']['end_exclusive'], 5)

    def test_conditioned_export_keeps_original_facts_and_drops_teacher_answer(self):
        direct = freeze_request(customer_state(), stage='response')
        target = {'clicked_item_ids': [1], 'purchased_item_ids': []}
        case = bind_case(dict(case_id='response:1', role='customer', stage='response',
            target=target, source_split='train', partition='fit'), direct)
        rebuild(case)
        other = {**case, 'target': {'clicked_item_ids': [], 'purchased_item_ids': []}}
        self.assertEqual(request_for(case, 'blind'), request_for(other, 'blind'))
        rationale = dict(stimulus='查询板鞋', knowledge='历史有相关点击', evaluation='可能点击',
                         evidence_refs={'stimulus':['query'], 'knowledge':['item:1'], 'evaluation':[]})
        def record(mode, action):
            return dict(case_id=case['case_id'], generation_mode=mode, sample_index=0,
                messages=request_for(case, mode)['messages'] + [{'role':'assistant',
                    'content':json.dumps({'rationale':rationale, 'action':action}, ensure_ascii=False)}])
        exported = export_rows([case], [record('blind', other['target']), record('answer_conditioned', target)], k=1)
        row = exported['sft_answer_conditioned'][0]
        self.assertEqual(row['messages'][:-1], case['student_request']['messages'])
        self.assertEqual(row['messages'][1], direct['messages'][1])


if __name__ == '__main__':
    unittest.main()
