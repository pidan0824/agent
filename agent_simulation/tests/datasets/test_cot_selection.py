from copy import deepcopy
import json

from agent_simulation.agents.context.requests import context_digest
from agent_simulation.datasets.cot_selection import describe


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


def test_price_contrast_counts_and_query_label_is_not_a_feature():
    assert describe(case(1))['features']['price_difference']
    assert describe(case(1,prices=(10,10)))['information']=='similar_candidates'
    a=case(2,stage='query');b=deepcopy(a);b['target']={'query':'手机'}
    x,y=describe(a),describe(b)
    assert x['features']==y['features'] and x['information']==y['information']
    assert x['public_key']==y['public_key'] and x['label_key']!=y['label_key']


import unittest
class DiagnosticTests(unittest.TestCase):
    test_features = staticmethod(test_price_contrast_counts_and_query_label_is_not_a_feature)
