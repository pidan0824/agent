"""V3 prose checks: observed bugs and scoped counterexamples."""

from copy import deepcopy
import json
import unittest
from agent_simulation.tests.evaluation.test_star_claims import new_case, new_record
from agent_simulation.evaluation.star_curation import (
    VERSION,
    student_request,
    request_for,
    check_output,
)
from agent_simulation.evaluation.star_consistency import text_flags, availability
from agent_simulation.evaluation.star_curation import rebuild_case as rebuild


def case(role="customer"):
    c = new_case(role)
    c["student_request"] = student_request(c["view"], role, c["student_request"], protocol=VERSION)
    return c


class ConsistencyTests(unittest.TestCase):
    def test_explicit_purchase_contradiction_and_consistent_alternative(self):
        c = case()
        action = {"clicked_item_ids": [1], "purchased_item_ids": [1]}
        for text, expected in (
            ("2最可能被购买。", True),
            ("1最可能被购买。", False),
            ("选择购买2。", True),
            ("不会购买。", True),
            ("备选2最可能被购买，但证据不足。", False),
            ("历史购买2。", False),
        ):
            self.assertEqual(
                "prose_action_mismatch"
                in text_flags({"evaluation": text}, c["view"], "customer", action),
                expected,
                text,
            )

    def test_separate_click_and_purchase(self):
        c = case()
        action = {"clicked_item_ids": [], "purchased_item_ids": [1]}
        self.assertIn(
            "prose_action_mismatch",
            text_flags({"evaluation": "1更可能被点击。"}, c["view"], "customer", action),
        )
        self.assertNotIn(
            "prose_action_mismatch",
            text_flags({"evaluation": "不会点击。选择购买1。"}, c["view"], "customer", action),
        )

    def test_price_scale_and_literal_price(self):
        c = case()
        c["view"]["candidate_context"][0]["price_raw"] = 7900
        for text, bad in (
            ("价格79.00", True),
            ("价格7900", False),
            ("商品79被点击", False),
            ("点击次数79", False),
        ):
            self.assertEqual(
                "price_raw_scaled"
                in text_flags({"knowledge": text}, c["view"], "customer", c["target"]),
                bad,
            )

    def test_visible_valid_small_price_not_assumed_scaled(self):
        c = case()
        c["view"]["candidate_context"][0]["price_raw"] = 7900
        c["view"]["candidate_context"][1]["price_raw"] = 79
        self.assertNotIn(
            "price_raw_scaled",
            text_flags({"knowledge": "价格79"}, c["view"], "customer", c["target"]),
        )

    def test_existing_shop_data_and_absent_cost_are_different(self):
        c = case("seller")
        p = c["view"]["owned_products"][0]
        p["shop"]["denominator_known_previous_quote"] = 4
        p["shop"]["up_products"] = 1
        for text, bad in (
            ("缺少最近的店铺活动数据。", True),
            ("已有同店记录不能确定本品方向。", False),
            ("缺少同店未来反应数据。", False),
            ("缺少成本与利润数据。", False),
        ):
            self.assertEqual(
                "visible_shop_evidence_claimed_missing"
                in text_flags({"uncertainty": text}, c["view"], "seller", c["target"]),
                bad,
                text,
            )

    def test_zero_observed_traffic_is_not_missing(self):
        c = case("seller")
        c["view"]["owned_products"][0]["market"] = {
            "click_records": {"own_value": 0},
            "exposure_records": {"own_value": 2},
        }
        flags = text_flags(
            {"uncertainty": "缺少近期曝光或点击响应数据。"},
            c["view"],
            "seller",
            c["target"],
        )
        self.assertIn("visible_traffic_evidence_claimed_missing", flags)
        self.assertNotIn(
            "visible_traffic_evidence_claimed_missing",
            text_flags(
                {"uncertainty": "现有曝光和点击记录不能确定未来购买。"},
                c["view"],
                "seller",
                c["target"],
            ),
        )

    def test_truly_missing_traffic_remains_allowed(self):
        c = case("seller")
        c["view"]["owned_products"][0]["market"] = {}
        c["view"]["owned_products"][0]["quote"].pop("traffic", None)
        self.assertEqual(
            text_flags({"uncertainty": "缺少近期曝光数据。"}, c["view"], "seller", c["target"]),
            [],
        )

    def test_decisive_seller_direction(self):
        c = case("seller")
        p = c["view"]["owned_products"][0]
        p["quote"]["last_valid_price_raw"] = 100
        action = {"prices": [{"item_id": p["item_id"], "price_raw": 110}]}
        self.assertIn(
            "prose_action_mismatch",
            text_flags({"hypothesis": "维持价格。"}, c["view"], "seller", action),
        )
        self.assertNotIn(
            "prose_action_mismatch",
            text_flags({"hypothesis": "上涨证据不足，可能维持。"}, c["view"], "seller", action),
        )

    def test_view_and_index_are_label_blind_and_old_data_rebuilds(self):
        for role in ("customer", "seller"):
            c = case(role)
            frozen = deepcopy(c["student_request"])
            if role == "customer":
                rebuild(c)
            c["target"] = {}
            self.assertEqual(student_request(c["view"], role, frozen, protocol=VERSION), frozen)
            self.assertTrue(availability(c["view"], role))
            self.assertEqual(list(frozen["final_schema"]["properties"]), ["rationale", "action"])

    def test_live_category_history_denial_is_scoped(self):
        c = case()
        for text, bad in (("用户历史中未见点击同类商品。", True), ("用户未点击当前商品。", False)):
            self.assertEqual(
                "visible_category_history_claimed_missing"
                in text_flags({"knowledge": text}, c["view"], "customer", c["target"]),
                bad,
            )

    def test_live_title_term_denial(self):
        c = case()
        for text, bad in (
            ("候选1类别为鞋，标题未提真皮，匹配度低。", True),
            ("候选2标题未提真皮，匹配度低。", False),
            ("候选1价格低。候选2标题未提真皮。", False),
        ):
            self.assertEqual(
                "visible_title_term_claimed_missing"
                in text_flags({"knowledge": text}, c["view"], "customer", c["target"]),
                bad,
            )

    def test_semantic_flags_survive_duplicate_reference_failure(self):
        c = case()
        row = new_record(c)
        value = json.loads(row["messages"][-1]["content"])
        value["rationale"]["evaluation"] = "选择点击2。"
        value["rationale"]["evidence_refs"]["knowledge"] = ["item:1", "item:1"]
        row["messages"][-1]["content"] = json.dumps(value)
        result = check_output(c, row)
        self.assertIn("prose_action_mismatch", result["reasons"])
        self.assertFalse(result["valid_format"])

    def test_integrated_reject_preserves_raw_output_and_private_input_removed(self):
        c = case()
        row = new_record(c)
        value = json.loads(row["messages"][-1]["content"])
        value["rationale"]["evaluation"] = "选择点击2。"
        row["messages"][-1]["content"] = json.dumps(value)
        before = deepcopy(row)
        self.assertIn("prose_action_mismatch", check_output(c, row)["reasons"])
        self.assertEqual(row, before)
        self.assertEqual(
            request_for(c, "answer_conditioned")["messages"][:-1],
            c["student_request"]["messages"],
        )


if __name__ == "__main__":
    unittest.main()
