"""Exercise the actual vendored loop through the ecommerce backend adapter."""

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import unittest
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

from agent_simulation.evaluation.star_official import (
    ROOT, PROVENANCE, run_round, training_rows,
)


def case(name, role="customer", stage="query"):
    return dict(case_id=name, role=role, stage=stage, partition="fit", source_split="train",
                target={"query": "鞋"}, previous_prices={},
                student_request={"messages": [{"role": "user", "content": "搜索历史：鞋"}],
                    "tools": [], "rationale_protocol": "shared-decision-context-v1",
                    "final_schema": {"type": "object", "required": ["rationale", "action"],
                        "additionalProperties": False, "properties": {
                            "rationale": {"type": "string"}, "action": {"type": "object",
                                "required": ["query"], "additionalProperties": False,
                                "properties": {"query": {"type": "string"}}}}}})


def reply(action):
    return {"role": "assistant", "content": json.dumps(
        {"rationale": "延续此前鞋类搜索。", "action": action}, ensure_ascii=False)}


class OfficialSTaRTests(unittest.TestCase):
    def test_pinned_source_and_only_documented_patch(self):
        for name, expected in PROVENANCE["upstream_sha256"].items():
            local = PROVENANCE["metadata_rename"].get(name, name)
            if name == "device_inference.py":
                expected = PROVENANCE["patched_device_inference_sha256"]
            self.assertEqual(hashlib.sha256((ROOT / "third_party" / "STaR" / local).read_bytes()).hexdigest(),
                             expected, name)

    def test_official_failure_fallback_and_odd_tail(self):
        cases = [case("right"), case("fallback"), case("wrong")]
        calls = []
        answers = [{"query": q} for q in ("鞋", "包", "鞋", "包", "手套")]
        def generate(request, task_id):
            calls.append(deepcopy(request["messages"]))
            return reply(answers[len(calls)-1]), None
        result = run_round(cases, generate)
        self.assertEqual([(r["case_id"], r["generation_mode"]) for r in result["records"]],
                         [("right", "blind"), ("fallback", "blind"), ("fallback", "answer_conditioned"),
                          ("wrong", "blind"), ("wrong", "answer_conditioned")])
        self.assertEqual(len(result["selected"]), 2)
        self.assertEqual([len(c) for c in calls], [1, 1, 2, 1, 2])
        rows = training_rows(cases, result["selected"])
        self.assertEqual(len({r["comparison_id"] for r in rows}), 1)
        for row in rows:
            self.assertEqual(row["messages"][:-1], cases[0]["student_request"]["messages"])
        # Completed records replay the upstream loop without another model call.
        replay = run_round(cases, records=result["records"])
        self.assertEqual(replay["selected"], result["selected"])
        resumed_calls = []
        def resume_generate(request, task_id):
            resumed_calls.append(task_id)
            return reply({"query": "鞋"}), None
        resumed = run_round(cases[:2], resume_generate, records=result["records"][:2])
        self.assertEqual(len(resumed_calls), 1)
        self.assertEqual(len(resumed["selected"]), 2)

    def test_fallback_preferences_share_public_prompt_and_exclude_heldout(self):
        from agent_simulation.evaluation.star_official import preference_candidates
        c=case("query-pair");answers=iter([{"query":"包"},c["target"]])
        result=run_round([c],lambda *a:(reply(next(answers)),None))
        pair,=preference_candidates([c],result)
        self.assertEqual(pair["prompt"],c["student_request"]["messages"])
        self.assertEqual(len(pair["chosen"]),1);self.assertEqual(len(pair["rejected"]),1)
        self.assertEqual(pair["preference_status"],"semantic_review_needed")
        self.assertNotIn("观测动作为",json.dumps(pair["prompt"],ensure_ascii=False))
        self.assertNotEqual(pair["chosen_trajectory_id"],pair["rejected_trajectory_id"])
        good=run_round([c],lambda *a:(reply(c["target"]),None))
        self.assertEqual(preference_candidates([c],good),[])
        c["partition"]="dev"
        with self.assertRaisesRegex(ValueError,"fit training"):
            preference_candidates([c],result)

    def test_keep_price_seller_participates_and_invalid_output_falls_back(self):
        seller = case("keep-price", "seller", "seller")
        # The official scheduler must not inspect a project-specific price-change rule.
        seller["target"] = {"prices": [{"item_id": 1, "price_raw": 100}]}
        seller["previous_prices"] = {"1": 100}
        seller["student_request"]["final_schema"]["properties"]["action"] = {
            "type": "object", "required": ["prices"], "properties": {"prices": {"type": "array"}}}
        calls = []
        def generate(request, task_id):
            calls.append(task_id)
            return (({"role": "assistant", "content": "{"}, "truncated") if len(calls) == 1
                    else (reply(seller["target"]), None))
        result = run_round([seller], generate)
        self.assertEqual(len(calls), 2)
        self.assertEqual(len(result["selected"]), 1)
        self.assertEqual(result["selected"][0]["generation_mode"], "answer_conditioned")

    def test_action_sets_ignore_order_but_preserve_membership(self):
        from agent_simulation.agents.actions import actions_equal, SUBMIT_RESPONSE
        from agent_simulation.evaluation.star_official import check_answer
        from agent_simulation.evaluation.star_requests import request_for
        c = case("sets", stage="response")
        c["target"] = {"clicked_item_ids": [1, 2], "purchased_item_ids": [2]}
        c["student_request"]["final_schema"]["properties"]["action"] = SUBMIT_RESPONSE["function"]["parameters"]
        def check(action):
            return check_answer(c, dict(generation_mode="blind",
                messages=request_for(c, "blind")["messages"] + [reply(action)]))
        self.assertTrue(check({"clicked_item_ids": [2, 1], "purchased_item_ids": [2]})["accepted"])
        self.assertFalse(check({"clicked_item_ids": [1], "purchased_item_ids": [2]})["accepted"])
        self.assertFalse(check({"clicked_item_ids": [1, 2, 2], "purchased_item_ids": [2]})["valid_format"])
        prices = [{"item_id": 1, "price_raw": 90}, {"item_id": 2, "price_raw": 95}]
        self.assertTrue(actions_equal({"prices": prices}, {"prices": prices[::-1]}))

    def test_old_record_format_is_rejected(self):
        c = case("old-record")
        rows = run_round([c], lambda *a: (reply(c["target"]), None))["records"]
        del rows[0]["record_protocol"]
        with self.assertRaisesRegex(ValueError, "Unsupported STaR records"):
            run_round([c], records=rows)

    def test_prompt_identity_and_generator_provenance(self):
        first = case("identity")
        second = deepcopy(first)
        second["student_request"]["messages"][0]["content"] += " extra context"
        generation = {"backend": "test", "model": "teacher", "seed": 42}
        a = run_round([first], lambda *a: (reply(first["target"]), None), generation=generation)
        b = run_round([second], lambda *a: (reply(second["target"]), None), generation=generation)
        self.assertNotEqual(a["records"][0]["task_id"], b["records"][0]["task_id"])
        x = training_rows([first], a["selected"])[0]
        y = training_rows([second], b["selected"])[0]
        self.assertNotEqual(x["trajectory_id"], y["trajectory_id"])
        self.assertEqual(x["generation"], generation)
        self.assertEqual(run_round([first], records=a["records"])["selected"], a["selected"])
        with self.assertRaisesRegex(ValueError, "Generation settings changed"):
            run_round([first], records=a["records"], generation={"model": "other"})

    def test_frozen_condition_matches_exact_saved_prompt(self):
        from agent_simulation.evaluation.star_requests import freeze_condition, request_for, record_prompt_matches
        c = case("replay")
        old = dict(generation_mode="answer_conditioned",
                   messages=request_for(c, "answer_conditioned")["messages"] + [reply(c["target"])])
        frozen = freeze_condition(deepcopy(c))
        original = request_for(frozen, "answer_conditioned")
        with patch("agent_simulation.agents.prompts.rationale.conditioned_instruction", return_value="updated wording"):
            self.assertEqual(request_for(frozen, "answer_conditioned"), original)
            self.assertFalse(record_prompt_matches(c, old))
            self.assertTrue(record_prompt_matches(frozen, old))
        bad = deepcopy(old)
        bad["messages"][0]["content"] += "changed fact"
        self.assertFalse(record_prompt_matches(c, bad))
        bad = deepcopy(old)
        bad["messages"][-2]["content"] = bad["messages"][-2]["content"].replace('"鞋"', '"包"')
        self.assertFalse(record_prompt_matches(c, bad))
        frozen["target"] = {"query": "包"}
        with self.assertRaisesRegex(ValueError, "target changed"):
            request_for(frozen, "answer_conditioned")

    def test_purchase_compatibility_skips_fallback_and_keeps_raw_output(self):
        from agent_simulation.agents.actions import SUBMIT_RESPONSE
        from agent_simulation.evaluation.star_requests import request_for
        from agent_simulation.evaluation.star_official import check_answer
        c = case("purchase", stage="response")
        c["target"] = {"clicked_item_ids": [], "purchased_item_ids": [7]}
        c["student_request"]["final_schema"]["properties"]["action"] = SUBMIT_RESPONSE["function"]["parameters"]
        action = {"clicked_item_ids": [7], "purchased_item_ids": [7]}
        record = dict(generation_mode="blind", messages=request_for(c, "blind")["messages"] + [reply(action)])
        self.assertFalse(check_answer(c, record)["accepted"])  # Archived cases retain exact policy.
        c["action_match_policy"] = "purchase_compatible"
        self.assertTrue(check_answer(c, record)["accepted"])
        self.assertFalse(check_answer(c, record)["exact_action"])
        calls = []
        def generate(request, task_id):
            calls.append(task_id)
            return reply(action), None
        result = run_round([c], generate)
        self.assertEqual(len(calls), 1)
        exported, = training_rows([c], result["selected"])
        self.assertEqual(json.loads(exported["messages"][-1]["content"])["action"], action)
        self.assertEqual(c["target"]["clicked_item_ids"], [])
        self.assertFalse(exported["exact_action"])
        self.assertEqual(result["response_metrics"]["blind"]["purchase_compatible_match"], 1)
        self.assertEqual(result["response_metrics"]["blind"]["complete_action_exact_match"], 0)

    def test_fit_only_and_incomplete_replay(self):
        c = case("a")
        c["partition"] = "dev"
        with self.assertRaisesRegex(ValueError, "fit"):
            run_round([c])
        with self.assertRaisesRegex(ValueError, "Missing blind"):
            run_round([case("b")])

    def test_default_cli_uses_official_loop_and_resumes(self):
        from experiments.star_curation import run, export
        c = case("cli")
        manifest = dict(cases_sha256="fixture", seed=9, max_new_tokens=512,
                        context_limit=32768, tokenizer="fixture", capacity_blocked=[])
        calls = []
        class Client:
            def __init__(self, *a, **kw):
                self.settings = kw
            def check_models(self):
                pass
            def close(self):
                pass
            def complete(self, request, *, call_id):
                calls.append(request)
                return reply({"query": "包" if len(calls) == 1 else "鞋"})
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = SimpleNamespace(release=root, output=root / "run", url="unused", model="fake",
                                   resume=False, timeout=1, engine="official")
            with patch("experiments.star_official.ROOT", root), patch(
                "agent_simulation.evaluation.star_requests.load_release", return_value=([c], manifest)
            ), patch("agent_simulation.inference.requests.load_tokenizer", return_value=object()), patch(
                "agent_simulation.inference.agentic.AgenticClient", Client
            ):
                run(args)
                args.resume = True
                run(args)
                self.assertEqual(len(calls), 2)
                args.records = args.output / "records.jsonl"
                args.output = root / "export"
                export(args)
                rows = [json.loads(line) for line in (args.output / "customer-sft.jsonl").read_text().splitlines()]
                self.assertEqual(len(rows), 1)
                self.assertEqual(rows[0]["generation"]["model"], "fake")
                summary = json.loads((args.output / "manifest.json").read_text())
                self.assertEqual(summary["generators"][0]["model"], "fake")
                self.assertEqual(rows[0]["messages"][:-1], c["student_request"]["messages"])


if __name__ == "__main__":
    unittest.main()
