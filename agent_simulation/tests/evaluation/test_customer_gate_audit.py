"""Offline full-request gate equivalence, multi-positive preservation and budget projection."""
from copy import deepcopy
import random
import unittest
from agent_simulation.evaluation.customer_gate_audit import audit_view, gate_request
from agent_simulation.evaluation.evidence_assessment import scene_gate
from agent_simulation.evaluation.customer_context import CurationTools
from agent_simulation.evaluation.customer_readable import readable_view
from agent_simulation.tests.evaluation.test_customer_background import source
from agent_simulation.tests.evaluation.test_context_optimization import CharacterTokenizer

class FullCustomerGateTests(unittest.TestCase):
    def view(self):
        return {"query":"红鞋","candidate_context":[
            {"item_id":1,"attributes":{"item_title":"红鞋","brand_name":"A","category_level3_name":"板鞋"}},
            {"item_id":2,"attributes":{"item_title":"红鞋","brand_name":"A","category_level3_name":"板鞋"}},
            {"item_id":3,"attributes":{"item_title":"红鞋","brand_name":"A","category_level3_name":"板鞋"}}],
            "history_events":[{"event_id":"event:1","time_index":1,"clicked_items":[{"item_id":1}],"purchased_items":[]}],
            "prior_interacted_products":{"products":[]}}

    def test_single_positive_and_no_action_match_existing_gate_randomized(self):
        rng=random.Random(17)
        for trial in range(100):
            n=rng.randrange(1,9)
            candidates=[{"item_id":i+1,"attributes":{
                "item_title":rng.choice(("红鞋","蓝鞋","红色布鞋","背包")),
                "brand_name":rng.choice(("A","B","无品牌","UNKNOWN")),
                "category_level3_name":rng.choice(("板鞋","帆布鞋","UNKNOWN"))}} for i in range(n)]
            view={"query":rng.choice(("红鞋","蓝色背包","no match")),"candidate_context":candidates,
                  "history_events":[],"prior_interacted_products":{"products":[
                    {"item_id":c["item_id"],**c["attributes"],"click_occurrences":1,"purchase_occurrences":rng.randrange(2)}
                    for c in candidates if rng.randrange(2)]}}
            for target in ({"clicked_item_ids":[],"purchased_item_ids":[]},
                           {"clicked_item_ids":[rng.randrange(1,n+1)],"purchased_item_ids":[]}):
                self.assertEqual(gate_request(view,target)["status"],scene_gate(view,target,"customer")["status"])

    def test_multiple_positives_never_become_distractors(self):
        g=gate_request(self.view(),{"clicked_item_ids":[1,2],"purchased_item_ids":[2]})
        self.assertEqual(g["status"],"ambiguous")
        self.assertEqual(g["explainable_positive_count"],1)
        self.assertEqual(g["positive_count"],2)
        self.assertEqual(g["negative_count"],1)
        self.assertEqual(g["positive_items"][1]["equivalent_distractor_witness_ids"],[3])

    def test_no_distractors_preserve_actions_and_require_same_id_history(self):
        view=self.view();view["candidate_context"]=view["candidate_context"][:2]
        g=gate_request(view,{"clicked_item_ids":[1,2],"purchased_item_ids":[]})
        self.assertEqual(g["negative_count"],0)
        self.assertEqual(g["explainable_positive_count"],1)
        self.assertEqual(g["reason"],"partially_distinguishable_observed_positive_items")

    def test_target_not_exposed_rejected(self):
        with self.assertRaises(ValueError):
            gate_request(self.view(),{"clicked_item_ids":[99],"purchased_item_ids":[]})

    def test_no_action_signal_is_not_a_no_click_cause(self):
        view=self.view()
        g=gate_request(view,{"clicked_item_ids":[],"purchased_item_ids":[]})
        self.assertEqual(g["status"],"explainable")
        self.assertFalse(g["no_action_cause_established"])
        view["history_events"]=[]
        self.assertEqual(gate_request(view,{"clicked_item_ids":[],"purchased_item_ids":[]})["status"],"ambiguous")

    def test_singleton_history_query_matching_behavior(self):
        view=self.view();view["candidate_context"]=view["candidate_context"][:1]
        self.assertEqual(gate_request(view,{"clicked_item_ids":[1],"purchased_item_ids":[]})["status"],"explainable")
        self.assertEqual(gate_request(view,{"clicked_item_ids":[],"purchased_item_ids":[]})["status"],"ambiguous")

    def test_history_projection_matches_stock_readable_budget(self):
        tok=CharacterTokenizer()
        for long_history in (False,True):
            for snapshot in (False,True):
                for budget in (500,2048,10000):
                    raw=source()["response_input"]
                    if not snapshot:raw.pop("behavioral_summary",None)
                    if long_history:
                        raw["history_cutoff_exclusive"]=100
                        raw["short_term_memory"]["search_history"]=[{
                            "session_id":i,"user_id":raw["profile"]["user_id"],"time_index":i,"query":"历史鞋"+str(i),
                            "clicked_items":[{"item_id":4 if i%2 else 9,"item_title":"真皮板鞋","brand_name":"品牌甲"}],
                            "purchased_items":[]} for i in range(1,16)]
                    raw["displayed_items"] += [{"item_id":100+i,"item_title":"其他鞋"+str(i),
                        "brand_name":"无品牌","category_level3_name":"UNKNOWN"} for i in range(20)]
                    before=deepcopy(raw)
                    stock=CurationTools({"response_input":raw},"response",mode="fixed",history_token_budget=budget,
                        tokenizer=tok,response_context_protocol="readable-v1",readable_stage="C",readable_history_policy="budgeted").initial_context()
                    fast,audit=audit_view(raw,tok,history_budget=budget)
                    full=readable_view(stock)
                    self.assertEqual(fast["history_events"],full["history_events"])
                    self.assertEqual(fast.get("prior_interacted_products"),full.get("prior_interacted_products"))
                    self.assertEqual(audit["history_tokens"],stock["readable_history_tokens"])
                    self.assertEqual(raw,before)
                    self.assertEqual(len(fast["candidate_context"]),len(raw["displayed_items"]))

    def test_projection_rejects_future_history(self):
        raw=source()["response_input"]
        raw["short_term_memory"]["search_history"][0]["time_index"]=raw["history_cutoff_exclusive"]
        with self.assertRaises(ValueError):audit_view(raw,CharacterTokenizer())
