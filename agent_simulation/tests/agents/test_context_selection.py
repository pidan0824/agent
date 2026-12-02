"""Relevant evidence selection preserves clocks, provenance and recorded choices."""
from copy import deepcopy
import unittest

from agent_simulation.agents.context.pricing_evidence import project_seller
from agent_simulation.agents.context.customer_evidence import response_evidence
from agent_simulation.agents.context.seller_references import category_relation
from agent_simulation.agents.retrieval.history import PreparedCustomerHistory
from agent_simulation.tests.agents.test_seller_evidence import state
from agent_simulation.tests.seller_context_fixture import memory


def segment(item, index, price):
    return dict(owner_id=10, item_id=item, clock='observed_time_index', records=[dict(
        index=index, price_raw=price, price_status='observed',
        exposure_records=1, click_records=0, purchase_records=0)])


class ContextSelectionTests(unittest.TestCase):
    def seller(self):
        ctx = state()
        for product in ctx['product_details']:
            product['category_level2_name'] = '衬衫'
        ctx['product_details'].extend([
            dict(item_id=2, item_title='纯棉衬衫', category_level2_name='衬衫'),
            dict(item_id=3, item_title='LED灯泡', category_level2_name='灯具')])
        ctx['retrieved_context']['history']['segments'] = [
            segment(2, 0, 100), segment(3, 1, 500), segment(2, 2, 100)]
        return ctx

    def test_category_fallback_and_unknown_are_distinct(self):
        self.assertTrue(category_relation(
            dict(category_level3_id=0, category_level2_name='衬衫'),
            dict(category_level3_name='UNKNOWN', category_level2_name='衬衫')))
        self.assertFalse(category_relation(dict(category_level3_id=2), dict(category_level3_id=3)))
        self.assertIsNone(category_relation(dict(category_level3_id=0), dict(category_level3_name='UNKNOWN')))

    def test_group_preserves_disjoint_intervals_counts_and_audit(self):
        ctx = self.seller()
        original = deepcopy(ctx)
        view, audit = project_seller(ctx)
        refs = view['history']['similar_evidence']
        self.assertEqual([r['item_id'] for r in refs], [2])
        self.assertEqual([r['observation_range'] for r in refs[0]['price_runs']], [[0, 0], [2, 2]])
        self.assertEqual(sum(r['observations'] for r in refs[0]['price_runs']), 2)
        self.assertEqual(audit['evidence']['H1']['record_keys'],
                         [['observed_time_index', 2, 0], ['observed_time_index', 2, 2]])
        self.assertEqual(ctx, original)

    def test_group_remaps_memory_and_retains_its_support(self):
        ctx = self.seller()
        m = memory(step=2)
        m['evidence_times'][0]['same_observations_in_retrieved_history'] = [
            dict(segment_number=2, record_number=1), dict(segment_number=3, record_number=1)]
        ctx['long_term_memory'] = [m]
        view, audit = project_seller(ctx)
        self.assertEqual(view['history']['long_term_memory'][0]['supporting_evidence_refs'], ['H1', 'H2'])
        self.assertEqual({r['item_id'] for r in view['history']['similar_evidence']}, {2, 3})
        self.assertEqual(project_seller(ctx, include_audit=False), (view, None))
        self.assertEqual(audit['evidence']['H2']['record_keys'], [['observed_time_index', 3, 1]])

    def test_filtered_reference_still_checks_future_and_foreign_facts(self):
        for field, value in [('index', 4), ('seller_id', 999)]:
            ctx = self.seller()
            ctx['retrieved_context']['history']['segments'][1]['records'][0][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                project_seller(ctx)

    def test_unrelated_continuity_preserves_ids_counts_and_topics(self):
        item = dict(item_id=3, item_title='长款皮衣', category_level3_name='皮衣', price_raw=19800)
        ctx = dict(query='袜子', displayed_items=[dict(item_id=1, category_level3_name='袜子')],
                   short_term_memory={'search_history': [dict(time_index=1, query='皮衣',
                       clicked_items=[item], purchased_items=[])]})
        result = response_evidence(deepcopy(ctx))
        event = result['short_term_memory']['search_history'][0]
        self.assertEqual(event['query'], '皮衣')
        self.assertEqual(event['clicked_items'], [dict(item_id=3, category_level3_name='皮衣')])
        self.assertEqual(event['purchased_items'], [])
        self.assertEqual(ctx['short_term_memory']['search_history'][0]['clicked_items'][0], item)

    def test_cross_brand_category_history_can_reach_semantic_ranking(self):
        old = []
        for i in range(1, 13):
            related = i in (8, 9)
            old.append(dict(time_index=i, query='训练装备' if i == 9 else '保暖装备',
                clicked_items=[dict(item_id=100+i, item_title='网面跑鞋' if i == 9 else '厚底靴',
                                    category_level3_id=3 if related else 5,
                                    brand_name='旧品牌')], purchased_items=[]))
        pool = PreparedCustomerHistory(7, 2).update(old, [], cutoff=13)
        products = [dict(item_id=1, category_level3_id=3, brand_name='新品牌')]
        def encoder(text):
            return [1., 0.] if '训练装备' in text or text == '夏季运动鞋' else [0., 1.]
        result = pool.retrieve('夏季运动鞋', products=products, embedder=encoder)
        self.assertEqual(result['returned_segments'], 1)
        self.assertEqual(result['segments'][0]['records'][0]['time_index'], 9)
        projected = response_evidence(dict(query='夏季运动鞋', displayed_items=products,
            short_term_memory={'search_history': pool.recent_history()},
            retrieved_context={'history': deepcopy(result)}))
        chosen = projected['retrieved_context']['history']['segments'][0]['records'][0]['clicked_items'][0]
        self.assertEqual(chosen['item_title'], '网面跑鞋')
        self.assertEqual(chosen['brand_name'], '旧品牌')
        self.assertEqual(pool.retrieve('夏季运动鞋', products=products, embedder=None)['segments'], [])


if __name__ == '__main__':
    unittest.main()
