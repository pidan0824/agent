import unittest
import json
from copy import deepcopy
from agent_simulation.training.realism_rewards import response_score, individual_score, CohortCalibration, score, behavior_features

class RealismRewardTests(unittest.TestCase):
    def test_purchase_click_compatibility_and_extra_items(self):
        target = dict(clicked_item_ids=[], purchased_item_ids=[1])
        self.assertEqual(response_score(dict(clicked_item_ids=[1], purchased_item_ids=[1]), target), 1)
        self.assertLess(response_score(dict(clicked_item_ids=[1,2], purchased_item_ids=[1]), target), 1)
        self.assertEqual(response_score(dict(clicked_item_ids=[], purchased_item_ids=[]), target), 0)

    def test_multiple_items_receive_partial_credit(self):
        target = dict(clicked_item_ids=[1,2], purchased_item_ids=[])
        self.assertAlmostEqual(response_score(dict(clicked_item_ids=[1], purchased_item_ids=[]), target), 2/3)
        self.assertLess(response_score(dict(clicked_item_ids=[1,2,3,4], purchased_item_ids=[]), target), 1)

    def test_seller_magnitude_and_direction(self):
        c = dict(stage="seller", previous_prices={"1":100}, target={"prices":[dict(item_id=1, price_raw=90)]})
        good = individual_score(c, c["target"])
        near = individual_score(c, {"prices":[dict(item_id=1, price_raw=91)]})
        wrong = individual_score(c, {"prices":[dict(item_id=1, price_raw=110)]})
        self.assertEqual(good, 1); self.assertGreater(near, wrong)

    def test_population_reward_varies_with_candidate_and_does_not_modify_baseline(self):
        c = dict(case_id="a", stage="response", target=dict(clicked_item_ids=[1], purchased_item_ids=[]))
        empty = dict(clicked_item_ids=[], purchased_item_ids=[])
        baseline = {"a":[empty, empty]}; saved = deepcopy(baseline)
        cal = CohortCalibration([c], baseline)
        self.assertGreater(cal.gain(c, c["target"]), cal.gain(c, empty))
        self.assertEqual(baseline, saved)

    def test_invalid_output_is_visible_and_intent_is_a_weak_independent_signal(self):
        c = dict(case_id="a", stage="response", target=dict(clicked_item_ids=[1], purchased_item_ids=[]),
                 student_request={"final_schema":{"type":"object","required":["action","rationale"],
                    "properties":{"action":{"type":"object","properties":{
                       "clicked_item_ids":{"type":"array","items":{"enum":[1,2]}},
                       "purchased_item_ids":{"type":"array","items":{"enum":[1,2]}}},
                       "required":["clicked_item_ids","purchased_item_ids"],"additionalProperties":False},
                       "rationale":{"type":"string"}},"additionalProperties":False}})
        bad = score(c,"not json")
        self.assertFalse(bad["valid"]); self.assertTrue(bad["error"]); self.assertEqual(bad["reward"],-1)
        wrong = json.dumps(dict(rationale="plausible words",action=dict(clicked_item_ids=[2],purchased_item_ids=[])))
        result = score(c,wrong,intent={1:0.,2:1.})
        self.assertAlmostEqual(result["reward"],.1)
        empty = dict(clicked_item_ids=[],purchased_item_ids=[])
        self.assertNotEqual(behavior_features(c,None).tolist(),behavior_features(c,empty).tolist())

    def test_repeated_correct_ids_recover_without_extra_reward(self):
        c = dict(case_id="a", stage="response", target=dict(clicked_item_ids=[1], purchased_item_ids=[]),
                 student_request={"final_schema":{"type":"object","required":["action"],
                    "properties":{"action":{"type":"object"}}}})
        result = score(c,json.dumps({"action":{"clicked_item_ids":[1,1],"purchased_item_ids":[]}}))
        self.assertTrue(result["valid"]); self.assertEqual(result["individual"],1)
        self.assertEqual(len(result["normalizations"]),1)

    def test_rationale_schema_error_does_not_erase_valid_behavior(self):
        c = dict(case_id="a", stage="response", target=dict(clicked_item_ids=[1], purchased_item_ids=[]),
                 student_request={"final_schema":{"type":"object","required":["action","rationale"],
                    "properties":{"action":{"type":"object"},"rationale":{"type":"string"}}}})
        result = score(c,json.dumps({"action":c["target"]}))
        self.assertTrue(result["valid"]); self.assertFalse(result["contract_valid"])
        self.assertEqual(result["individual"],1)
        self.assertAlmostEqual(result["reward"],.95)
        self.assertTrue(result["contract_error"])
