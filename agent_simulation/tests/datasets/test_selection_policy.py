from collections import Counter
from copy import deepcopy
import json
import unittest

from agent_simulation.datasets.selection_policy import load_policy, apportion, capped_allocation, cross_quotas
from agent_simulation.datasets.cot_selection import select_cases, describe
from agent_simulation.tests.datasets.test_cot_selection import case
from agent_simulation.agents.context.requests import context_digest


def view_case(c, view):
    for key in ('direct_request','student_request'):
        c[key]['messages'][1]['content']=json.dumps(view)
    c['context_sha256']=context_digest(c['direct_request']['messages'])
    return c


def response(i,tier='usable'):
    c=case(i,prices=(10,10) if tier=='limited' else (10,20))
    view=json.loads(c['direct_request']['messages'][1]['content'])
    if tier=='rich':view['short_term_memory']['search_history']=[{'query':'茶叶','time_index':1}]
    return view_case(c,view)


def config(budget=20):
    p=load_policy()
    for stage in p['stages'].values():stage['budget']=0
    p['stages']['response']['budget']=budget
    return p


class PolicyTests(unittest.TestCase):
    def test_integer_allocation_and_shortfalls(self):
        self.assertEqual(apportion(10,{'keep':.4,'up':.3,'down':.3}),{'keep':4,'up':3,'down':3})
        desired,actual=capped_allocation(10,{'a':.8,'b':.2,'off':0},{'a':1,'b':9,'off':20})
        self.assertEqual(desired,{'a':8,'b':2,'off':0})
        self.assertEqual(actual,{'a':1,'b':9,'off':0})
        self.assertEqual(capped_allocation(10,{'a':.8,'b':.2},{'a':1,'b':9},redistribute=False)[1],{'a':1,'b':2})
        columns,table=cross_quotas({'a':1,'b':1,'c':1,'d':1},{'rich':.5,'usable':.35,'limited':.15})
        self.assertEqual(columns,{'rich':2,'usable':1,'limited':1})
        self.assertTrue(all(sum(v.values())==1 for v in table.values()))
        self.assertEqual({q:sum(v[q] for v in table.values()) for q in columns},columns)

    def test_invalid_configuration_fails_explicitly(self):
        for key,value in [('shortfall','typo'),('quality_enabled',1),('actor_cap',0)]:
            p=load_policy();p[key]=value
            with self.assertRaises(ValueError):load_policy(p)
        for weight in (-1,float('nan'),float('inf')):
            p=load_policy();p['stages']['seller']['scenes']['keep']=weight
            with self.assertRaises(ValueError):load_policy(p)
        p=load_policy();p['features']['typo']=1
        with self.assertRaises(ValueError):load_policy(p)

    def test_independent_budgets_exact_scene_shares_and_input_order(self):
        behaviors=['click_only','click_purchase','purchase_only','no_action']
        cases=[case(i+1,behavior=behaviors[i%4]) for i in range(100)]
        p=config();p['quality_enabled']=False
        p['stages']['response']['scenes']=dict(zip(behaviors,[.4,.3,.2,.1]))
        selected,audit,r=select_cases(cases,config=p)
        self.assertEqual(r['quotas']['response']['scene_actual'],dict(zip(behaviors,[8,6,4,2])))
        self.assertEqual(select_cases(list(reversed(cases)),config=p)[0],selected)
        self.assertEqual(len(selected),20)

    def test_quality_quota_preserves_limited_information(self):
        cases=[response(i+1,tier) for i,tier in enumerate(['rich']*15+['usable']*10+['limited']*10)]
        p=config();p['stages']['response']['scenes']={k:int(k=='no_action') for k in p['stages']['response']['scenes']}
        p['stages']['response']['quality']={'rich':.5,'usable':.3,'limited':.2}
        selected,audit,r=select_cases(cases,config=p)
        self.assertEqual(Counter(m['quality'] for m in audit if m['selected']),{'rich':10,'usable':6,'limited':4})
        self.assertEqual(len(selected),20)
        self.assertTrue(all(m['reason']=='quota' for m in audit if m['selected']))

    def test_explicit_backfill_and_quality_disable(self):
        cases=[response(i+1) for i in range(20)]
        p=config(10);p['stages']['response']['scenes']={k:int(k=='no_action') for k in p['stages']['response']['scenes']}
        p['stages']['response']['quality']={'rich':.5,'usable':.3,'limited':.2}
        selected,audit,r=select_cases(cases,config=p)
        self.assertEqual(len(selected),10)
        self.assertEqual(r['quotas']['response']['substitutions'],{'quota':3,'quality_backfill':7})
        p['shortfall']='leave'
        self.assertEqual(len(select_cases(cases,config=p)[0]),3)
        p['quality_enabled']=False
        self.assertEqual(len(select_cases(cases,config=p)[0]),10)

    def test_old_repetition_and_seller_ids_do_not_inflate_quality(self):
        c=case(1,stage='query')
        view={'short_term_memory':{'search_history':[{'query':q,'time_index':i} for i,q in enumerate(['鞋子','鞋子','茶叶','手机','洗发水'])]}}
        self.assertEqual(describe(view_case(c,view))['quality'],'usable')
        c=response(2,'limited');v=json.loads(c['direct_request']['messages'][1]['content'])
        v['displayed_items'][0]['seller_id']=1;v['displayed_items'][1]['seller_id']=2
        self.assertEqual(describe(view_case(c,v))['quality'],'limited')

    def test_action_label_does_not_change_information_tier(self):
        a=response(1,'rich');b=deepcopy(a)
        b['target']={'clicked_item_ids':[1],'purchased_item_ids':[1]}
        x,y=describe(a),describe(b)
        self.assertNotEqual(x['scene'],y['scene'])
        self.assertEqual((x['quality'],x['quality_reasons']),(y['quality'],y['quality_reasons']))

    def test_seller_reference_recency_and_own_price_changes(self):
        c=case(1);c.update(stage='seller',role='seller',target={'prices':[{'item_id':1,'price_raw':100}]})
        peer={'item_title':'不相似的商品','brand_name':'茶品牌','reference_price_time_index':980,'reference_price_raw':100}
        view={'schema':'seller-decision-evidence-v7','decision':{'history_end_exclusive':1000},
              'current_state':{'products':[{'item_id':1,'product':{'item_title':'红茶罐装','brand_name':'茶品牌'},'last_observed_quote':{'price_raw':100}}]},
              'history':{'price_changes':[{'observations':1,'observed_quote_changes':0}]},
              'external_reference':[{'item_id':1,'competitors':[peer]}]}
        p=load_policy();p['features']['reference_max_age']=10
        self.assertEqual(describe(view_case(c,view),p)['quality'],'limited')
        peer['reference_price_time_index']=995
        self.assertEqual(describe(view_case(c,view),p)['quality'],'usable')
        view['history']['price_changes'][0]['observed_quote_changes']=1
        self.assertEqual(describe(view_case(c,view),p)['quality'],'rich')
        peer['reference_price_time_index']=1000
        self.assertEqual(describe(view_case(c,view),p)['features']['close_fresh_references'],0)
        peer['reference_price_time_index']=995;peer['reference_price_raw']=None
        self.assertEqual(describe(view_case(c,view),p)['features']['close_fresh_references'],0)
