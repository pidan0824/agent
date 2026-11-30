"""Offline STaR contracts: exposure provenance, label-free display, selection and export."""

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

from agent_simulation.evaluation.star_curation import (
    LEGACY_VERSION,
    customer_view,
    student_request,
    request_for,
    check_output,
    plan,
    export_rows,
    eligible,
    encoded,
)
from agent_simulation.inference.vllm import _generation_schema
from experiments.star_curation import rebuild, load_release, write_rows, write_json
from agent_simulation.data.common import sha256


def fixture():
    shoes = {
        "item_id": 1,
        "item_title": "真皮 板鞋",
        "brand_name": "甲",
        "category_level2_name": "鞋",
        "category_level3_name": "板鞋",
        "seller_name": "鞋店",
        "price_raw": 999,
        "price_observed_time_index": 2,
    }
    other = {**shoes, "item_id": 2, "item_title": "帆布 板鞋", "seller_name": "另一店"}
    food = {
        "item_id": 9,
        "item_title": "玉米",
        "category_level2_name": "食品",
        "category_level3_name": "玉米",
        "seller_name": "菜店",
    }
    inp = {
        "profile": {"user_id": 7},
        "history_cutoff_exclusive": 20,
        "query": "真皮 板鞋",
        "displayed_items": [shoes, other],
        "short_term_memory": {
            "search_history": [
                {
                    "session_id": 10,
                    "time_index": 2,
                    "query": "板鞋",
                    "clicked_items": [shoes],
                    "purchased_items": [],
                },
                {
                    "session_id": 11,
                    "time_index": 3,
                    "query": "玉米",
                    "clicked_items": [],
                    "purchased_items": [food],
                },
            ]
        },
        "behavioral_summary": {
            "observed_time_index": 5,
            "recent_clicked_item_ids": [1, 1, 9],
            "recent_purchased_item_ids": [9],
            "item_details": [shoes, food],
        },
    }
    exposures = [
        {"session_id": 12, "user_id": 7, "time_index": 20, "item_id": i, "price_raw": p}
        for i, p in [(1, 100), (2, 200)]
    ]
    view = customer_view(inp, exposures, session_id=12)
    return {
        "case_id": "response:12",
        "role": "customer",
        "stage": "response",
        "partition": "fit",
        "source_split": "train",
        "actor_id": 7,
        "source_request_id": 12,
        "scene_id": "12",
        "source_input": inp,
        "exposures": exposures,
        "view": view,
        "student_request": student_request(view, "customer", protocol=LEGACY_VERSION),
        "target": {"clicked_item_ids": [1], "purchased_item_ids": []},
    }


def record(
    case,
    mode="blind",
    index=0,
    action=None,
    claims=None,
    text="候选1标题含真皮；历史记录有点击，不能确定本次购买。",
):
    if case["role"] == "customer":
        rationale = {
            "claims": (
                claims
                if claims is not None
                else [{"type": "history_action", "item_id": 1, "action": "click"}]
            ),
            "stimulus": "查询真皮板鞋。",
            "knowledge": text,
            "evaluation": "依据有限，点击与购买分开判断。",
            "evidence_refs": {
                "stimulus": ["query"],
                "knowledge": ["item:1"],
                "evaluation": [],
            },
        }
    else:
        rationale = {
            "claims": [{"type": "observation_count", "n": 1}],
            "hypothesis": "证据不足以解释本次方向与幅度。",
            "uncertainty": "仅有一次报价观测。",
            "evidence": [{"reference": "quote", "statement": "只有一次有效报价观测。"}],
        }
    return {
        "case_id": case["case_id"],
        "generation_mode": mode,
        "sample_index": index,
        "messages": request_for(case, mode)["messages"]
        + [
            {
                "role": "assistant",
                "content": encoded(
                    {
                        "rationale": rationale,
                        "action": action if action is not None else case["target"],
                    }
                ),
            }
        ],
    }


def seller():
    from agent_simulation.agents.decisions import action_output
    from agent_simulation.agents.agentic import teacher_output

    view = {
        "owned_products": [
            {
                "item_id": 8,
                "quote": {"valid_quote_observation_count": 1, "reference": "quote"},
                "shop": {
                    "denominator_known_previous_quote": 0,
                    "up_products": 0,
                    "down_products": 0,
                    "reference": "shop",
                },
            }
        ]
    }
    base = {
        "final_schema": teacher_output(
            action_output("seller", price_ids=[8])["final_schemas"]
        )
    }
    schema = base["final_schema"]["properties"]["rationale"]
    # The production Seller builder projects compact fields and constrains visible IDs.
    schema["properties"] = {
        k: schema["properties"][k] for k in ("hypothesis", "evidence", "uncertainty")
    }
    schema["required"] = list(schema["properties"])
    schema["properties"]["evidence"]["items"] = {
        "type": "object",
        "properties": {
            "reference": {"type": "string", "enum": ["quote", "shop"]},
            "statement": {"type": "string"},
        },
        "required": ["reference", "statement"],
        "additionalProperties": False,
    }
    return {
        "case_id": "seller:8",
        "role": "seller",
        "stage": "seller",
        "actor_id": 4,
        "source_request_id": 8,
        "source_split": "train",
        "partition": "fit",
        "previous_prices": {"8": 100},
        "target": {"prices": [{"item_id": 8, "price_raw": 120}]},
        "view": view,
        "student_request": student_request(
            view, "seller", base, protocol=LEGACY_VERSION
        ),
    }


class StarTests(unittest.TestCase):
    def test_current_price_for_every_candidate(self):
        c = fixture()
        self.assertEqual(
            [p["price_raw"] for p in c["view"]["candidate_context"]], [100, 200]
        )
        self.assertEqual(
            [p["price_rank_ascending"] for p in c["view"]["candidate_comparison"]],
            [1, 2],
        )
        self.assertNotIn(
            "历史价格不代表", c["student_request"]["messages"][0]["content"]
        )

    def test_exposure_owner_time_request_and_missing(self):
        c = fixture()
        for key in ("user_id", "time_index", "session_id"):
            rows = deepcopy(c["exposures"])
            rows[0][key] += 1
            with self.assertRaises(ValueError):
                customer_view(c["source_input"], rows, session_id=12)
        with self.assertRaises(ValueError):
            customer_view(c["source_input"], [], session_id=12)

    def test_history_must_be_prior_and_owned(self):
        c = fixture()
        for key, value in (("time_index", 20), ("user_id", 99)):
            inp = deepcopy(c["source_input"])
            inp["short_term_memory"]["search_history"][0][key] = value
            with self.assertRaises(ValueError):
                customer_view(inp, c["exposures"], session_id=12)
        inp = deepcopy(c["source_input"])
        inp["behavioral_summary"]["observed_time_index"] = 20
        with self.assertRaises(ValueError):
            customer_view(inp, c["exposures"], session_id=12)

    def test_label_mutation_does_not_change_view_or_prompt(self):
        c = fixture()
        original = deepcopy(c["student_request"])
        c["target"] = {"clicked_item_ids": [], "purchased_item_ids": [2]}
        rebuild(c)
        self.assertEqual(c["student_request"], original)

    def test_related_history_full_unrelated_folded_no_count_addition(self):
        v = fixture()["view"]
        self.assertEqual(len(v["history_events"]), 1)
        self.assertEqual(
            v["prior_interacted_products"]["products"][0]["click_occurrences"], 2
        )
        self.assertEqual(
            v["other_history_summary"]["event_interaction_category_counts"], {"玉米": 1}
        )
        self.assertEqual(
            v["other_history_summary"]["snapshot_product_category_counts"], {"玉米": 1}
        )
        self.assertNotIn("recent_clicked_item_ids", encoded(v))
        self.assertTrue(v["candidate_comparison"][0]["past_same_item_click"])
        self.assertFalse(v["candidate_comparison"][0]["past_same_item_purchase"])

    def test_unique_terms_are_unique_against_all_others(self):
        c = fixture()
        inp = c["source_input"]
        inp["displayed_items"].append({**inp["displayed_items"][0], "item_id": 3})
        exposures = c["exposures"] + [{**c["exposures"][0], "item_id": 3}]
        v = customer_view(inp, exposures, session_id=12)
        self.assertEqual(v["candidate_comparison"][0]["unique_query_terms"], [])

    def test_price_ties_and_unknowns(self):
        c = fixture()
        c["exposures"][1]["price_raw"] = 100
        v = customer_view(c["source_input"], c["exposures"], session_id=12)
        self.assertEqual(
            [r["price_rank_ascending"] for r in v["candidate_comparison"]], [1, 1]
        )
        c["exposures"][1]["price_raw"] = None
        v = customer_view(c["source_input"], c["exposures"], session_id=12)
        self.assertIsNone(v["candidate_comparison"][1]["price_rank_ascending"])

    def test_refs_exclude_folded_products_schema_preserved(self):
        schema = fixture()["student_request"]["final_schema"]
        refs = schema["properties"]["rationale"]["properties"]["evidence_refs"][
            "properties"
        ]["knowledge"]["items"]["enum"]
        self.assertIn("item:1", refs)
        self.assertNotIn("item:9", refs)
        self.assertNotIn("event:11", refs)
        converted = _generation_schema(schema)
        self.assertEqual(
            converted["properties"]["rationale"]["properties"]["evidence_refs"][
                "properties"
            ]["knowledge"]["items"]["enum"],
            refs,
        )

    def test_claim_count_uncapped_and_duplicates_rejected(self):
        c = fixture()
        claims = [
            {"type": "candidate_title_has", "item_id": 1, "term": t}
            for t in ["真", "皮", "真皮", "板", "鞋", "板鞋", "真皮 板鞋"]
        ]
        self.assertTrue(check_output(c, record(c, claims=claims))["accepted"])
        claims.append(dict(reversed(list(claims[0].items()))))
        self.assertIn(
            "duplicate_claim", check_output(c, record(c, claims=claims))["reasons"]
        )

    def test_false_purchase_and_false_title_rejected(self):
        c = fixture()
        for claim in (
            {"type": "history_action", "item_id": 1, "action": "purchase"},
            {"type": "candidate_title_lacks", "item_id": 1, "term": "真皮"},
        ):
            self.assertFalse(check_output(c, record(c, claims=[claim]))["accepted"])

    def test_leak_and_current_price_checks(self):
        c = fixture()
        for text in ("目标价100", "当前动作是点击", "价格100元", "商品1价格200"):
            self.assertFalse(check_output(c, record(c, text=text))["accepted"], text)
        self.assertTrue(
            check_output(c, record(c, text="商品1价格100。证据有限。"))["accepted"]
        )

    def test_empty_claims_insufficiency_allowed(self):
        c = fixture()
        self.assertTrue(
            check_output(c, record(c, claims=[], text="信息不足以区分候选。"))[
                "accepted"
            ]
        )

    def test_no_early_fallback_and_deterministic_seeds(self):
        c = fixture()
        wrong = {"clicked_item_ids": [2], "purchased_item_ids": []}
        jobs = plan([c], [record(c, action=wrong)], k=2)
        self.assertEqual(
            [(j["generation_mode"], j["sample_index"]) for j in jobs], [("blind", 1)]
        )
        self.assertEqual(jobs, plan([c], [record(c, action=wrong)], k=2))
        with self.assertRaises(ValueError):
            plan([c], [record(c, "answer_conditioned")], k=2)

    def test_fallback_only_after_all_failed(self):
        c = fixture()
        wrong = {"clicked_item_ids": [2], "purchased_item_ids": []}
        records = [record(c, index=i, action=wrong) for i in range(2)]
        jobs = plan([c], records, k=2)
        self.assertEqual([j["generation_mode"] for j in jobs], ["answer_conditioned"])
        records[1] = record(c, index=1)
        self.assertEqual(plan([c], records, k=2), [])

    def test_conditioned_export_removes_private_message(self):
        c = fixture()
        wrong = {"clicked_item_ids": [2], "purchased_item_ids": []}
        records = [record(c, action=wrong), record(c, "answer_conditioned")]
        out = export_rows([c], records, k=1)
        row = out["sft_answer_conditioned"][0]
        self.assertEqual(row["messages"][:-1], c["student_request"]["messages"])
        self.assertEqual(row["messages"][-1], records[-1]["messages"][-1])
        self.assertEqual(row["generation_mode"], "answer_conditioned")
        self.assertEqual(out["dpo_blind"], [])

    def test_blind_dpo_same_prompt_no_invalid_format(self):
        c = fixture()
        wrong = record(
            c, index=1, action={"clicked_item_ids": [2], "purchased_item_ids": []}
        )
        bad = record(c, index=2)
        bad["messages"][-1]["content"] = "bad"
        out = export_rows([c], [record(c), wrong, bad], k=3)
        pair = out["dpo_blind"][0]
        self.assertEqual(len(out["dpo_blind"]), 1)
        self.assertEqual(pair["prompt"], c["student_request"]["messages"])
        self.assertEqual(pair["chosen"], [record(c)["messages"][-1]])

    def test_factually_wrong_blind_is_rejected_pair(self):
        c = fixture()
        bad = record(
            c,
            index=1,
            claims=[{"type": "history_action", "item_id": 1, "action": "purchase"}],
        )
        out = export_rows([c], [record(c), bad], k=2)
        self.assertEqual(len(out["sft_blind"]), 1)
        self.assertEqual(len(out["dpo_blind"]), 1)

    def test_deduplicate_sft_and_dpo(self):
        c = fixture()
        wrong = {"clicked_item_ids": [2], "purchased_item_ids": []}
        out = export_rows(
            [c],
            [record(c, index=i, action=wrong if i >= 2 else None) for i in range(4)],
            k=4,
        )
        self.assertEqual(len(out["sft_blind"]), 1)
        self.assertEqual(len(out["dpo_blind"]), 1)

    def test_missing_rationale_falls_back_to_action_only(self):
        c = fixture()
        wrong = {"clicked_item_ids": [2], "purchased_item_ids": []}
        out = export_rows(
            [c],
            [record(c, action=wrong), record(c, "answer_conditioned", action=wrong)],
            k=1,
        )
        self.assertEqual(len(out["action_only"]), 1)
        self.assertEqual(
            json.loads(out["action_only"][0]["messages"][-1]["content"]), c["target"]
        )

    def test_seller_keep_has_no_calls_and_up_down_have_calls(self):
        c = seller()
        self.assertEqual(len(plan([c], k=2)), 2)
        c["target"]["prices"][0]["price_raw"] = 80
        self.assertTrue(eligible(c))
        c["target"]["prices"][0]["price_raw"] = 100
        self.assertEqual(plan([c]), [])
        self.assertEqual(
            export_rows([c], [])["action_only"][0]["reason"], "seller_keep"
        )

    def test_seller_claim_check_and_conditioned_export(self):
        c = seller()
        bad = record(c)
        value = json.loads(bad["messages"][-1]["content"])
        value["action"]["prices"][0]["price_raw"] = 100
        bad["messages"][-1]["content"] = encoded(value)
        out = export_rows([c], [bad, record(c, "answer_conditioned")], k=1)
        self.assertEqual(len(out["sft_answer_conditioned"]), 1)

    def test_unknown_mode_duplicate_attempt_and_dev_blocked(self):
        c = fixture()
        r = record(c)
        r["generation_mode"] = "unknown"
        with self.assertRaises(ValueError):
            plan([c], [r])
        with self.assertRaises(ValueError):
            plan([c], [record(c), record(c)])
        c["partition"] = "dev"
        with self.assertRaises(ValueError):
            plan([c])

    def test_forged_acceptance_or_wrong_prompt_does_not_bypass(self):
        c = fixture()
        r = record(c, action={"clicked_item_ids": [2], "purchased_item_ids": []})
        r["accepted"] = True
        self.assertFalse(check_output(c, r)["accepted"])
        r = record(c)
        r["messages"][0]["content"] += "changed"
        self.assertFalse(check_output(c, r)["accepted"])
        r = record(c)
        r["generation_error"] = "length"
        self.assertFalse(check_output(c, r)["accepted"])

    def test_release_hash_and_view_rebuild(self):
        c = fixture()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_rows(root / "cases.jsonl", [c])
            write_json(
                root / "manifest.json",
                {
                    "protocol": "star-curation-v1",
                    "cases_sha256": sha256(root / "cases.jsonl"),
                },
            )
            loaded = load_release(root)[0]
            self.assertEqual(loaded, [c])
            schema = loaded[0]["student_request"]["final_schema"]
            self.assertEqual(list(schema["properties"]), ["rationale", "action"])
            visible = json.loads(loaded[0]["student_request"]["messages"][1]["content"])
            self.assertLess(
                list(visible).index("query"), list(visible).index("history_events")
            )
            with (root / "cases.jsonl").open("a") as out:
                out.write("\n")
            with self.assertRaises(ValueError):
                load_release(root)
        c["view"]["query"] = "changed"
        with self.assertRaises(ValueError):
            rebuild(c)

    def test_explicit_runner_resume_with_fake_client_only(self):
        from argparse import Namespace
        from unittest.mock import patch
        from experiments.star_curation import run

        c = fixture()
        manifest = {
            "cases_sha256": "fixture",
            "k": 2,
            "fallback_k": 1,
            "seed": 9,
            "max_new_tokens": 768,
            "context_limit": 32768,
            "tokenizer": "fixture",
            "capacity_blocked": [],
            "temperature": 0.7,
        }
        calls = []

        class FakeClient:
            def __init__(self, *a, **kw):
                self.seed = None

            def close(self):
                pass

            def check_models(self):
                pass

            def complete(self, request, *, call_id):
                conditioned = len(request["messages"]) == 3
                mode = "answer_conditioned" if conditioned else "blind"
                calls.append((mode, self.seed))
                wrong = {"clicked_item_ids": [2], "purchased_item_ids": []}
                return record(c, mode, action=None if conditioned else wrong)[
                    "messages"
                ][-1]

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "run"
            args = Namespace(
                release=root,
                output=out,
                url="unused",
                model="fake",
                resume=False,
                timeout=1,
            )
            with patch("experiments.star_curation.ROOT", root), patch(
                "experiments.star_curation.load_release", return_value=([c], manifest)
            ), patch(
                "experiments.star_curation.load_tokenizer", return_value=object()
            ), patch(
                "agent_simulation.inference.agentic.AgenticClient", FakeClient
            ):
                run(args)
                self.assertEqual(
                    [m for m, _ in calls], ["blind", "blind", "answer_conditioned"]
                )
                self.assertEqual(len(set(s for _, s in calls)), 3)
                args.resume = True
                run(args)
                self.assertEqual(len(calls), 3)
                args.model = "different"
                with self.assertRaises(ValueError):
                    run(args)

    def test_agentic_client_payload_keeps_reference_enum(self):
        import httpx
        from unittest.mock import patch
        from agent_simulation.inference.agentic import AgenticClient

        c = fixture()
        captured = []

        def transport(req):
            captured.append(json.loads(req.content))
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {"finish_reason": "stop", "message": record(c)["messages"][-1]}
                    ]
                },
            )

        with patch(
            "agent_simulation.inference.agentic.prepare_request",
            return_value=(c["student_request"], 1),
        ):
            client = AgenticClient(
                "http://test/v1",
                "fake",
                object(),
                transport=httpx.MockTransport(transport),
            )
            try:
                client.complete(c["student_request"], call_id="test")
            finally:
                client.close()
        schema = captured[0]["response_format"]["json_schema"]["schema"]
        rationale = schema["properties"]["rationale"]["properties"]
        self.assertNotIn("maxItems", rationale["claims"])
        self.assertEqual(
            rationale["evidence_refs"]["properties"]["knowledge"]["items"]["enum"],
            c["student_request"]["final_schema"]["properties"]["rationale"][
                "properties"
            ]["evidence_refs"]["properties"]["knowledge"]["items"]["enum"],
        )

    def test_training_objectives_and_incomplete_dpo_exclusion(self):
        c = fixture()
        bad = record(c, index=1)
        bad["generation_error"] = "length"
        out = export_rows([c], [record(c), bad], k=2)
        self.assertEqual(out["dpo_blind"], [])
        row = out["sft_blind"][0]
        self.assertEqual(row["sft_objective"], "cot")
        self.assertEqual(row["min_rationale_scenes"], 1)
        self.assertTrue(row["comparison_id"])
        wrong = {"clicked_item_ids": [2], "purchased_item_ids": []}
        out = export_rows(
            [c],
            [record(c, action=wrong), record(c, "answer_conditioned", action=wrong)],
            k=1,
        )
        self.assertEqual(out["action_only"][0]["sft_objective"], "action_only")


if __name__ == "__main__":
    unittest.main()
