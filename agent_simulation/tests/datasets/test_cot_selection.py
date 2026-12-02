from copy import deepcopy
import json

from agent_simulation.agents.context.requests import context_digest
from agent_simulation.datasets.cot_selection import describe, select_cases


def case(i, *, stage='response', actor=None, parent=None, behavior='no_action', prices=(10,20)):
    view={'profile':{'user_id':actor or i},'short_term_memory':{'search_history':[]},
          'query':'茶叶','displayed_items':[{'item_id':j+1,'item_title':'红茶','price_raw':p} for j,p in enumerate(prices)]}
    if stage=='query':
        view.pop('query');view.pop('displayed_items')
    messages=[{'role':'system','content':'task'},{'role':'user','content':json.dumps(view)}]
    target={'query':'红茶'} if stage=='query' else {
        'clicked_item_ids':[1] if behavior in ('click_only','click_purchase') else [],
        'purchased_item_ids':[1] if behavior in ('purchase_only','click_purchase') else []}
    request={'messages':messages,'final_schema':{'type':'object'}}
    return dict(case_id=str(i),role='customer',stage=stage,actor_id=actor or i,source_request_id=parent or i,
                partition='fit',source_split='train',target=target,direct_request=deepcopy(request),
                student_request={**deepcopy(request), 'final_schema':{'type':'object','properties':{'action':{'type':'object'}}}},
                context_sha256=context_digest(messages))


def test_coverage_caps_and_heldout_immutability():
    cases=[case(i+1,behavior=b) for i,b in enumerate(['click_only','click_purchase','purchase_only','no_action']*3)]
    heldout=case(50);heldout['partition']='dev';cases.append(heldout)
    original=deepcopy(cases)
    selected,audit,report=select_cases(cases,per_stage=4)
    assert len({m['features']['behavior'] for m in audit if m['selected']})==4
    assert report['fit_after']==4 and report['heldout_unchanged']==1
    assert next(c for c in selected if c['partition']=='dev')==heldout
    assert cases==original
    assert select_cases(list(reversed(cases)),per_stage=4)[0]==selected


def test_price_contrast_counts_and_query_label_is_not_a_feature():
    assert describe(case(1))['features']['price_difference']
    assert describe(case(1,prices=(10,10)))['information']=='similar_candidates'
    a=case(2,stage='query');b=deepcopy(a);b['target']={'query':'手机'}
    x,y=describe(a),describe(b)
    assert x['features']==y['features'] and x['information']==y['information']
    assert x['public_key']==y['public_key'] and x['label_key']!=y['label_key']


def test_exact_duplicates_conflicts_capacity_and_parent_caps():
    a=case(1);duplicate=deepcopy(a);duplicate['case_id']='2'
    conflict=deepcopy(a);conflict['case_id']='3';conflict['target']['clicked_item_ids']=[1]
    blocked=case(4)
    selected,audit,_=select_cases([a,duplicate,conflict,blocked],per_stage=10,blocked=['4'])
    assert len(selected)==2
    assert sum(m['reason']=='exact_duplicate' for m in audit)==1
    assert all(m['public_input_label_conflict'] for m in audit if m['case_id']!='4')
    cases=[case(i,actor=99,parent=1,prices=(10,i+20)) for i in range(1,8)]
    assert len(select_cases(cases,per_stage=10,parent_cap=2)[0])==2
    assert len(select_cases(cases,per_stage=10,parent_cap=5,actor_cap=1)[0])==1


import unittest


class SelectionTests(unittest.TestCase):
    test_coverage = staticmethod(test_coverage_caps_and_heldout_immutability)
    test_features = staticmethod(test_price_contrast_counts_and_query_label_is_not_a_feature)
    test_caps = staticmethod(test_exact_duplicates_conflicts_capacity_and_parent_caps)

def test_action_order_does_not_create_duplicate_or_conflict():
    a = case(100, behavior="click_purchase")
    a["target"]["clicked_item_ids"] = [1, 2]
    b = deepcopy(a)
    b["case_id"] = "reordered"
    b["target"]["clicked_item_ids"] = [2, 1]
    selected, audit, _ = select_cases([a, b], per_stage=4)
    assert len(selected) == 1
    assert sum(r["reason"] == "exact_duplicate" for r in audit) == 1
    assert not any(r["public_input_label_conflict"] for r in audit)
    assert a["target"]["clicked_item_ids"] == [1, 2]
    assert b["target"]["clicked_item_ids"] == [2, 1]


SelectionTests.test_action_order = staticmethod(test_action_order_does_not_create_duplicate_or_conflict)
