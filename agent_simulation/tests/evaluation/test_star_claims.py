"""V2 finite claims, provenance, leakage, and compatibility regression contracts."""

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from argparse import Namespace
import httpx

from agent_simulation.tests.evaluation.test_star_curation import fixture, seller, record
from agent_simulation.evaluation.star_curation import (
    FINITE_VERSION as VERSION,
    LEGACY_VERSION,
    student_request,
    request_for,
    check_output,
    export_rows,
)
from agent_simulation.evaluation.star_claims import (
    claim_catalog,
    expanded_claims,
    leakage_hits,
)
from agent_simulation.agents.schemas import validate_arguments
from experiments.star_curation import rebuild, run


def new_case(role="customer"):
    c = fixture() if role == "customer" else seller()
    c["student_request"] = student_request(c["view"], role, c["student_request"], protocol=VERSION)
    return c


def new_record(c, mode="blind", claims=None, text=None, action=None):
    row = record(c, mode, action=action)
    value = json.loads(row["messages"][-1]["content"])
    value["rationale"]["claims"] = (
        claims
        if claims is not None
        else (
            {"history_click:1": True} if c["role"] == "customer" else {"observation_count:1": True}
        )
    )
    if text is not None:
        value["rationale"]["knowledge" if c["role"] == "customer" else "hypothesis"] = text
    row["messages"][-1]["content"] = json.dumps(value, ensure_ascii=False)
    return row


class ClaimV2Tests(unittest.TestCase):
    def test_new_default_old_protocol_explicit(self):
        c = new_case()
        self.assertEqual(c["student_request"]["rationale_protocol"], VERSION)
        self.assertEqual(fixture()["student_request"]["rationale_protocol"], LEGACY_VERSION)
        self.assertIsInstance(
            json.loads(new_record(c)["messages"][-1]["content"])["rationale"]["claims"],
            dict,
        )
        rebuild(c)

    def test_no_unbounded_claim_arrays_or_fixed_count_cap(self):
        c = new_case()
        schema = c["student_request"]["final_schema"]["properties"]["rationale"]
        self.assertEqual(list(schema["properties"])[-1], "claims")
        claims = schema["properties"]["claims"]
        self.assertEqual(claims["type"], "object")
        self.assertFalse(claims["additionalProperties"])
        self.assertNotIn("maxItems", claims)
        self.assertNotIn("maxProperties", claims)
        # Every available true fact can be represented, each at most once.
        all_facts = {key: True for key in claim_catalog(c["view"], "customer")}
        validate_arguments(all_facts, claims)

    def test_only_true_visible_history_keys(self):
        c = new_case()
        catalog = claim_catalog(c["view"], "customer")
        self.assertIn("history_click:1", catalog)
        self.assertNotIn("history_purchase:1", catalog)
        self.assertNotIn("history_click:9", catalog)
        self.assertNotIn("title_has:1:甲", catalog)
        self.assertNotIn("title_has:1:鞋店", catalog)
        self.assertNotIn("title_has:1:100", catalog)

    def test_unknown_keys_false_values_and_list_rejected(self):
        c = new_case()
        for claims in (
            {"history_purchase:1": True},
            {"history_click:1": False},
            [],
            {"observation_count:99": True},
        ):
            self.assertFalse(check_output(c, new_record(c, claims=claims))["accepted"])

    def test_duplicate_raw_object_key_rejected(self):
        c = new_case()
        r = new_record(c)
        r["messages"][-1]["content"] = r["messages"][-1]["content"].replace(
            '"history_click:1": true',
            '"history_click:1": true, "history_click:1": true',
        )
        self.assertIn("Duplicate JSON key", str(check_output(c, r)["reasons"]))

    def test_seller_counts_cannot_be_other_market_numbers(self):
        c = new_case("seller")
        catalog = claim_catalog(c["view"], "seller")
        self.assertEqual(set(catalog), {"observation_count:1", "shop_change:0:0:0"})
        self.assertTrue(check_output(c, new_record(c))["accepted"])
        self.assertFalse(
            check_output(c, new_record(c, claims={"observation_count:100": True}))["accepted"]
        )

    def test_finite_keys_label_independent(self):
        c = new_case()
        before = deepcopy(c["student_request"])
        c["target"] = {"clicked_item_ids": [], "purchased_item_ids": [2]}
        rebuild(c)
        self.assertEqual(c["student_request"], before)

    def test_claim_expansion_retains_types_without_changing_original(self):
        c = new_case()
        selected = {"history_click:1": True}
        self.assertEqual(
            expanded_claims(selected, c["view"], "customer"),
            [{"type": "history_action", "item_id": 1, "action": "click"}],
        )
        self.assertEqual(selected, {"history_click:1": True})

    def test_empty_claims_insufficiency_allowed(self):
        c = new_case()
        self.assertTrue(
            check_output(c, new_record(c, claims={}, text="现有信息不足以区分候选。"))["accepted"]
        )

    def test_conditioned_prompt_has_no_teacher_occupation(self):
        for role in ("customer", "seller"):
            c = new_case(role)
            teacher = request_for(c, "answer_conditioned")
            self.assertEqual(teacher["messages"][:-1], c["student_request"]["messages"])
            self.assertNotIn("教师", teacher["messages"][-1]["content"])
            self.assertIn("不是用户身份", teacher["messages"][-1]["content"])
            self.assertIn("模拟当前", c["student_request"]["messages"][0]["content"])

    def test_private_source_and_identity_leaks_rejected(self):
        c = new_case()
        for phrase in (
            "教师私有动作条件中显示227325被点击并购买",
            "用户的教师身份",
            "给定动作说明选择更好",
            "本条说明提供了输出约束",
            "teacher-only instruction",
            "provided action is evidence",
        ):
            self.assertIn(
                "private_generation_instruction",
                check_output(c, new_record(c, "answer_conditioned", text=phrase))["reasons"],
            )

    def test_live_requested_quote_is_not_input_evidence(self):
        c = new_case("seller")
        text = (
            "历史最后一次有效报价为3699，当前请求的报价为3696，依据报价历史，这是可能的价格下调。"
        )
        row = new_record(c, "answer_conditioned", text=text)
        self.assertIn("private_generation_instruction", check_output(c, row)["reasons"])
        self.assertEqual(leakage_hits({"hypothesis": "当前请求商品的历史报价为3699。"}), [])

    def test_teacher_product_title_alone_is_not_a_leak(self):
        self.assertEqual(leakage_hits({"knowledge": "教师节礼物的标题包含贺卡。"}), [])

    def test_original_conditioned_output_preserved_and_appendix_removed(self):
        c = new_case()
        wrong = {"clicked_item_ids": [2], "purchased_item_ids": []}
        rows = [new_record(c, action=wrong), new_record(c, "answer_conditioned")]
        out = export_rows([c], rows, k=1)
        row = out["sft_answer_conditioned"][0]
        self.assertEqual(row["messages"][:-1], c["student_request"]["messages"])
        self.assertEqual(row["messages"][-1], rows[-1]["messages"][-1])
        self.assertEqual(row["rationale_protocol"], VERSION)

    def test_v2_runner_requires_actual_decoder_setting(self):
        c = new_case()
        manifest = {
            "cases_sha256": "fixture",
            "k": 1,
            "fallback_k": 1,
            "seed": 9,
            "max_new_tokens": 768,
            "context_limit": 32768,
            "tokenizer": "fixture",
            "capacity_blocked": [],
            "temperature": 0.7,
        }
        for enabled in (False, True):
            calls = []

            def transport(request):
                self.assertEqual(request.url.path, "/server_info")
                return httpx.Response(
                    200,
                    json={
                        "vllm_config": {
                            "structured_outputs_config": {
                                "backend": "xgrammar",
                                "disable_any_whitespace": enabled,
                            }
                        }
                    },
                )

            class FakeClient:
                def __init__(self, *a, **kw):
                    self.http = httpx.Client(
                        base_url="http://test/v1/",
                        transport=httpx.MockTransport(transport),
                    )

                def close(self):
                    self.http.close()

                def check_models(self):
                    pass

                def complete(self, request, *, call_id):
                    calls.append(call_id)
                    return new_record(c)["messages"][-1]

            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                args = Namespace(
                    release=root,
                    output=root / "run",
                    url="unused",
                    model="fake",
                    resume=False,
                    timeout=1,
                )
                with (
                    patch("experiments.star_curation.ROOT", root),
                    patch(
                        "experiments.star_curation.load_release",
                        return_value=([c], manifest),
                    ),
                    patch("experiments.star_curation.load_tokenizer", return_value=object()),
                    patch("agent_simulation.inference.agentic.AgenticClient", FakeClient),
                ):
                    if enabled:
                        run(args)
                        self.assertEqual(len(calls), 1)
                    else:
                        with self.assertRaisesRegex(ValueError, "disable_any_whitespace"):
                            run(args)
                        self.assertEqual(calls, [])

    def test_negative_title_keys_are_true_and_from_visible_query_terms(self):
        c = new_case()
        catalog = claim_catalog(c["view"], "customer")
        self.assertIn("title_lacks:2:真皮", catalog)
        self.assertNotIn("title_lacks:1:真皮", catalog)
        self.assertNotIn("title_lacks:1:官方正品", catalog)

    def test_v2_refuses_claims_first_schema_order(self):
        c = new_case()
        props = c["student_request"]["final_schema"]["properties"]["rationale"]["properties"]
        c["student_request"]["final_schema"]["properties"]["rationale"]["properties"] = {
            "claims": props["claims"],
            **{k: v for k, v in props.items() if k != "claims"},
        }
        with self.assertRaisesRegex(ValueError, "property order"):
            rebuild(c)


if __name__ == "__main__":
    unittest.main()
