"""Readable protocol contracts, provenance and offline export; no model services."""
from copy import deepcopy
import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch
import unittest
import httpx

from agent_simulation.agents.agentic import AgenticOptions, initial_agentic_request
from agent_simulation.agents.schemas import validate_arguments
from agent_simulation.evaluation.customer_context import CurationTools, ContextCache
from agent_simulation.evaluation.customer_evidence import encode_context, check_evidence
from agent_simulation.evaluation.customer_readable import (
    mark_readable, readable_view, semantic_values, view_values, budget_readable)
from agent_simulation.evaluation.trajectories import (
    trajectory_messages, generate_trajectory, OutcomeScorer, score_group, digest)
from agent_simulation.evaluation.customer_filtering import export_training, OptionPredictor
from agent_simulation.evaluation.customer_curation import observed_action_rows
from agent_simulation.tests.evaluation.test_customer_background import source
from agent_simulation.tests.evaluation.test_context_optimization import CharacterTokenizer
from agent_simulation.tests.ekb_fixture import rationale

TOKENIZER = CharacterTokenizer()


def binding(stage="A", policy="frozen", raw=None):
    return CurationTools(raw or source(), "response", mode="fixed", concise=True,
        history_token_budget=10000, tokenizer=TOKENIZER,
        response_context_protocol="readable-v1", readable_stage=stage, readable_history_policy=policy)


def trajectory(ctx):
    r = rationale()
    from agent_simulation.evaluation.customer_readable import ekb_version
    if ekb_version(ctx) == "ekb-compact-v1":
        r = {k: v for k, v in r.items() if k in ("stimulus", "knowledge", "evaluation", "evidence_refs")}
    r["evidence_refs"] = {"stimulus": ["query"], "knowledge": ["item:9"], "evaluation": ["item:4"]}
    action = {"clicked_item_ids": [4], "purchased_item_ids": []}
    return {"stage": "response", "role": "customer", "response_style": "ekb", "context_protocol": "readable-v1",
            "evidence_context": ctx, "rationale": r, "final_action": action,
            "messages": [{"role": "user", "content": encode_context(ctx)},
                         {"role": "assistant", "content": json.dumps({"rationale": r, "action": action})}]}


class ReadableTests(unittest.TestCase):
    def test_a_preserves_all_fact_values_and_has_no_transport_hashes(self):
        old = CurationTools(source(), "response", mode="fixed", history_token_budget=10000,
                            tokenizer=TOKENIZER).initial_context()
        new = binding().initial_context()
        canonical = {k: v for k, v in new.items() if k not in (
            "context_protocol", "readable_stage", "readable_history_policy")}
        self.assertEqual(old, canonical)
        view = readable_view(new)
        self.assertEqual(semantic_values(old), view_values(view))
        text = encode_context(new)
        for ref in old["facts"]:
            self.assertNotIn(ref, text)
        self.assertNotIn("fact_layout", text)
        self.assertNotIn("fact_ref", text)
        self.assertIn("clicked_items", text)
        self.assertIn("related_history", text)

    def test_stages_change_one_factor_at_a_time_and_cache_does_not_mix(self):
        cache = ContextCache()
        values, systems = [], []
        for stage in ("A", "B", "C"):
            b = CurationTools(source(), "response", mode="fixed", concise=True,
                history_token_budget=10000, tokenizer=TOKENIZER, context_cache=cache,
                response_context_protocol="readable-v1", readable_stage=stage, readable_history_policy="frozen")
            ctx = b.initial_context()
            values.append(readable_view(ctx))
            systems.append(trajectory_messages(b, role="customer", stage="response", theory=True)[1][0])
        a, b, c = deepcopy(values)
        for p in a["candidate_context"]:
            p.pop("related_history", None); p.pop("snapshot_interactions", None)
        a["readable_stage"] = b["readable_stage"]
        self.assertEqual(a, b)
        b["readable_stage"] = c["readable_stage"]
        self.assertEqual(b, c)
        self.assertEqual(systems[0], systems[1])
        self.assertNotEqual(systems[1], systems[2])
        self.assertNotIn("Past interaction counts indicate familiarity", systems[2]["content"])

    def test_readable_citations_pass_and_transcript_or_sidecar_mutations_fail(self):
        ctx = binding().initial_context()
        t = trajectory(ctx)
        self.assertTrue(check_evidence(t)["accepted"])
        mutations = ("view", "actor", "time", "reference", "final")
        for name in mutations:
            bad = deepcopy(t)
            if name == "view":
                bad["messages"][0]["content"] = bad["messages"][0]["content"].replace("品牌甲", "篡改品牌")
            elif name == "actor":
                f = next(f for f in bad["evidence_context"]["facts"].values() if f["kind"] == "background")
                f["actor_id"] = 999
            elif name == "time":
                f = next(f for f in bad["evidence_context"]["facts"].values() if f["kind"] == "background")
                f["time_index"] = 999
            elif name == "reference":
                bad["rationale"]["evidence_refs"]["knowledge"] = ["item:999"]
            else:
                bad["final_action"]["clicked_item_ids"] = []
            with self.subTest(name=name):
                self.assertFalse(check_evidence(bad)["accepted"])

    def test_prior_prices_validated_even_if_uncited(self):
        ctx = binding().initial_context()
        key = "Pexample"
        ctx["facts"][key] = {"kind": "product", "source_id": "item:4", "item_id": 4,
                            "field": "price_raw", "value": 20, "time_index": 10}
        with self.assertRaisesRegex(ValueError, "strictly-prior"):
            mark_readable(ctx)

    def test_hidden_snapshot_counts_are_not_mapped_through_candidate_id(self):
        from agent_simulation.evaluation.customer_readable import reference_map
        ctx = binding("B").initial_context()
        ctx["readable_history_policy"] = "budgeted"
        ctx["facts"] = {k: f for k, f in ctx["facts"].items() if f["field"] != "item_history"}
        refs = reference_map(ctx)
        self.assertNotIn("snapshot", refs)
        self.assertTrue(all(ctx["facts"][ref]["kind"] == "product" for ref in refs["item:4"]))

    def test_frozen_sidecar_cannot_be_missing(self):
        t = trajectory(binding().initial_context());del t["evidence_context"]
        self.assertFalse(check_evidence(t)["accepted"])

    def test_query_unchanged_and_autonomous_response_rejected(self):
        raw = source()
        legacy = CurationTools(raw, "query", mode="fixed").initial_context()
        readable = CurationTools(raw, "query", mode="fixed", response_context_protocol="readable-v1",
                                 readable_stage="C").initial_context()
        self.assertEqual(legacy, readable)
        with self.assertRaisesRegex(ValueError, "fixed"):
            CurationTools(raw, "response", mode="autonomous", response_context_protocol="readable-v1")

    def test_no_budget_message_readable_fixed_legacy_retains_it(self):
        for protocol, count in (("readable-v1", 2), ("legacy", 3)):
            b = CurationTools(source(), "response", mode="fixed", concise=True,
                history_token_budget=10000, tokenizer=TOKENIZER, response_context_protocol=protocol)
            _, messages = trajectory_messages(b, role="customer", stage="response", theory=True)
            request, _, index = initial_agentic_request(messages, [], AgenticOptions(max_model_calls=1),
                omit_runtime_budget=protocol == "readable-v1")
            self.assertEqual(len(request), count)
            self.assertEqual(index is None, protocol == "readable-v1")
            if protocol == "readable-v1":
                self.assertNotIn('"enum"', request[0]["content"])

    def test_budget_uses_complete_records_and_labels_do_not_affect_selection(self):
        ctx = binding("B").initial_context()
        new = budget_readable(ctx, tokenizer=TOKENIZER, budget=3000)
        view = readable_view(new)
        fields = {key: view[key] for key in ("history_events", "prior_interacted_products") if key in view}
        cost = len(TOKENIZER.encode(json.dumps(fields, ensure_ascii=False, separators=(",", ":")),
                                    add_special_tokens=False))
        self.assertEqual(cost, new["readable_history_tokens"])
        self.assertLessEqual(cost, 3000)
        for p in view["prior_interacted_products"]["products"]:
            expected = next(f["value"] for f in ctx["facts"].values()
                            if f["field"] == "item_history" and f["item_id"] == p["item_id"])
            expected = {k: v for k, v in expected.items() if k != "seller_id"}
            self.assertEqual(p, expected)
        changed = source();changed["response_target"] = {"clicked_item_ids": [999], "purchased_item_ids": [999]}
        self.assertEqual(binding("B", "budgeted").initial_context(),
                         binding("B", "budgeted", changed).initial_context())

    def test_generation_checker_and_export_keep_readable_rationale(self):
        b = binding("C")
        t = trajectory(b.initial_context())
        response = t["messages"][-1]
        async def complete(request, call_id):
            return deepcopy(response)
        model = SimpleNamespace(model="fixture", seed=1, acomplete=complete)
        generated = asyncio.run(generate_trajectory(b, model, role="customer", actor_id=7, stage="response",
            record_id=11, source_split="train", catalog_identity="fixture",
            options=AgenticOptions(max_model_calls=1), sample_index=0))
        self.assertEqual(generated["status"], "ok")
        self.assertTrue(generated["evidence_quality"]["accepted"])
        self.assertEqual(len(generated["prompt"]), 2)
        target = t["final_action"]
        score_group([generated], target, OutcomeScorer())
        row = {"stage": "response", "dataset": "fixture", "cid": "one", "tid": 0, "variant": "strong",
               "source_split": "train", "trajectory": generated, "reachable": True,
               "choice_cnt": 2, "prob": None}
        with TemporaryDirectory() as path:
            report = export_training([row], Path(path), sft_only=True)
            self.assertEqual(report["response_sft"], 1)
            saved = json.loads((Path(path) / "sft.jsonl").read_text())
            self.assertEqual(saved["context_protocol"], "readable-v1")
            self.assertEqual(saved["messages"], generated["messages"])

    def test_readable_cot_comparison_preserves_reviewed_explanation(self):
        from agent_simulation.evaluation.customer_cot import prepare_comparison
        from agent_simulation.evaluation.customer_filtering import combine_observed_sft
        raw = source()
        action = {"clicked_item_ids": [4], "purchased_item_ids": []}
        raw["response_target"] = action
        b = binding("C", raw=raw)
        t = trajectory(b.initial_context())
        _, prompt = trajectory_messages(b, role="customer", stage="response", theory=True)
        prompt, _, _ = initial_agentic_request(prompt, [], AgenticOptions(max_model_calls=1))
        t.update(trajectory_id="readable-teacher", source_split="train", status="ok", actor_id=7,
                 source_request_id=11, scene_id="11", dataset_manifest_sha256="fixture",
                 initial_state_id="readable-state", candidate_item_ids=[4, 5], tools=[],
                 action_mode="multi_item", target=action, prompt=prompt,
                 messages=prompt + [t["messages"][-1]])
        observed = observed_action_rows(raw, 11, "train", "fixture", policies=("full",),
                    history_token_budget=10000, tokenizer=TOKENIZER,
                    response_context_protocol="readable-v1", readable_stage="C", readable_history_policy="frozen")
        self.assertEqual(len(combine_observed_sft([], [], observed)), 2)
        reviews = {t["trajectory_id"]: {"trajectory_id": t["trajectory_id"],
            "messages_sha256": digest(t["messages"]), "verdict": "pass",
            "reason": "Offline fixture only", "reviewer": "test"}}
        records = [{"source_split": "train", "variant": "strong", "trajectory": t}]
        direct, cot, report, _, _ = prepare_comparison(records, observed, reviews)
        self.assertEqual(report["rationale_scenes"], 1)
        self.assertEqual(cot[-1]["messages"], t["messages"])
        self.assertEqual(direct[-1]["messages"][1:-1], cot[-1]["messages"][1:-1])

    def test_probability_inputs_use_the_same_readable_view(self):
        b = binding("B")
        client = SimpleNamespace(tokenizer=TOKENIZER, model="fixture", http=Mock())
        client.http.post.side_effect = RuntimeError("captured")
        with patch("agent_simulation.evaluation.customer_filtering.prompt_tokens", return_value=[1]) as capture:
            with self.assertRaisesRegex(RuntimeError, "captured"):
                OptionPredictor(client).score(b, {"rationale": {}, "trace": {"tools": []}})
            value = json.loads(capture.call_args_list[0].args[0][1]["content"])
        self.assertEqual(value["context"], readable_view(b.initial_context()))
        self.assertNotIn("facts", value["context"])

    def test_decoder_receives_strict_schema_with_short_prompt(self):
        from agent_simulation.inference.agentic import AgenticClient
        b = binding()
        schemas, messages = trajectory_messages(b, role="customer", stage="response", theory=True)
        from agent_simulation.agents.agentic import teacher_output
        expected = teacher_output(schemas, customer_ekb=True)
        seen = []
        def handler(request):
            body = json.loads(request.content);seen.append(body)
            return httpx.Response(200, json={"choices": [{"finish_reason": "stop",
                "message": {"role": "assistant", "content": "{}"}}]})
        from contextlib import closing
        with patch("agent_simulation.inference.requests.prompt_tokens", return_value=[1]), closing(
                AgenticClient("http://fixture/v1", "fixture", TOKENIZER,
                              transport=httpx.MockTransport(handler))) as client:
            client.complete({"messages": messages, "tools": [], "final_schema": expected}, call_id="offline")
        payload = seen[0]
        self.assertEqual(payload["response_format"]["json_schema"]["strict"], True)
        self.assertIn("action", payload["response_format"]["json_schema"]["schema"]["properties"])

    def test_customer_budgeted_view_hides_metadata_and_history_ids(self):
        from agent_simulation.evaluation.customer_readable import HISTORY_PRODUCT_FIELDS, CUSTOMER_RULES
        ctx = binding("C", "budgeted").initial_context()
        view = readable_view(ctx)
        for key in ("context_protocol", "readable_stage", "readable_history_policy",
                    "history_token_budget", "history_scope", "memory_status", "information_mode"):
            self.assertNotIn(key, view)
        self.assertNotIn("limitations", view["behavior_features"])
        snapshot = view["prior_interacted_products"]
        self.assertNotIn("recent_clicked_item_ids", snapshot)
        self.assertNotIn("recent_purchased_item_ids", snapshot)
        self.assertTrue(all("seller_id" not in p for p in snapshot["products"]))
        for event in view["history_events"]:
            for field in ("clicked_items", "purchased_items"):
                self.assertTrue(all(set(p) <= set(HISTORY_PRODUCT_FIELDS) for p in event.get(field, [])))
        _, messages = trajectory_messages(binding("C", "budgeted"), role="customer", stage="response", theory=True)
        self.assertNotIn("submit prices", messages[0]["content"])
        self.assertNotIn("business 30-day", messages[0]["content"])
        self.assertIn("货币和单位未确认", messages[0]["content"])

    def test_shared_candidate_shop_can_be_restored_without_changing_attributes(self):
        raw = source()
        for p in raw["response_input"]["displayed_items"]:
            p.update(seller_id=12, seller_name="共同店铺")
        ctx = binding("C", "budgeted", raw).initial_context()
        view = readable_view(ctx)
        self.assertEqual(view["candidate_shop"], {"seller_id": 12, "seller_name": "共同店铺"})
        for p, original in zip(view["candidate_context"], ctx["candidate_context"]):
            self.assertNotIn("seller_name", p["attributes"])
            self.assertEqual({**view["candidate_shop"], **p["attributes"]}, original["attributes"])

    def test_new_budgeted_generation_omits_runtime_message_and_checks_references(self):
        b = binding("C", "budgeted")
        t = trajectory(b.initial_context())
        t["rationale"]["evidence_refs"]["knowledge"] = ["query"]
        t["messages"][-1]["content"] = json.dumps({"rationale": t["rationale"], "action": t["final_action"]})
        async def complete(request, call_id):
            self.assertEqual(len(request["messages"]), 2)
            self.assertNotIn("Runtime budget", json.dumps(request["messages"]))
            return deepcopy(t["messages"][-1])
        generated = asyncio.run(generate_trajectory(b, SimpleNamespace(model="fixture", seed=1, acomplete=complete),
            role="customer", actor_id=7, stage="response", record_id=11, source_split="train",
            catalog_identity="fixture", options=AgenticOptions(max_model_calls=1), sample_index=0))
        self.assertTrue(generated["evidence_quality"]["accepted"])

    def test_saved_budgeted_v1_sidecars_still_render_the_original_view(self):
        from agent_simulation.evaluation.customer_readable import mark_readable
        ctx = binding("C").initial_context()
        ctx["readable_history_policy"] = "budgeted"  # Old sidecars have no presentation revision.
        self.assertIn("context_protocol", readable_view(ctx))
        self.assertIn("limitations", readable_view(ctx)["behavior_features"])
        self.assertNotIn("context_protocol", readable_view(mark_readable(ctx, "C", "budgeted")))

    def test_enabling_readable_defaults_to_budgeted_and_legacy_is_still_default(self):
        readable = CurationTools(source(), "response", mode="fixed", concise=True,
            history_token_budget=10000, tokenizer=TOKENIZER, response_context_protocol="readable-v1",
            readable_stage="C").initial_context()
        self.assertEqual(readable["readable_history_policy"], "budgeted")
        self.assertNotIn("recent_clicked_item_ids", readable_view(readable)["prior_interacted_products"])
        old = CurationTools(source(), "response", mode="fixed").initial_context()
        self.assertNotIn("context_protocol", old)

class VisibleHistoryReferenceTests(unittest.TestCase):
    """Readable item IDs cite only the action facts displayed in history events."""

    def setUp(self):
        from agent_simulation.evaluation.customer_readable import reference_map
        raw = source()
        event = raw["response_input"]["short_term_memory"]["search_history"][0]
        item = {"item_id": 99, "item_title": "历史商品", "price_raw": 320.0}
        event["clicked_items"] = [deepcopy(item)]
        event["purchased_items"] = [deepcopy(item)]
        self.context = binding("C", "budgeted", raw=raw).initial_context()
        self.reference_map = reference_map
        self.record = trajectory(self.context)
        self.record["rationale"]["evidence_refs"]["knowledge"] = ["item:99"]
        self.sync_rationale(self.record)
        self.history_refs = {f["field"]: ref for ref, f in self.context["facts"].items()
                             if f["kind"] == "history"}

    def sync_rationale(self, record):
        record["messages"][-1]["content"] = json.dumps(
            {"rationale": record["rationale"], "action": record["final_action"]},
            ensure_ascii=False)

    def test_visible_product_maps_to_both_displayed_action_facts(self):
        self.assertEqual(set(self.reference_map(self.context)["item:99"]),
                         {self.history_refs["clicked_items"], self.history_refs["purchased_items"]})

    def test_hidden_event_product_does_not_get_an_alias(self):
        view = readable_view(self.context)
        view["history_events"] = []
        self.assertNotIn("item:99", self.reference_map(self.context, view))

    def test_hidden_action_field_does_not_get_an_alias(self):
        view = readable_view(self.context)
        del view["history_events"][0]["purchased_items"]
        self.assertEqual(self.reference_map(self.context, view)["item:99"],
                         [self.history_refs["clicked_items"]])

    def test_visible_item_must_belong_to_its_source_fact(self):
        view = readable_view(self.context)
        view["history_events"][0]["clicked_items"] = [{"item_id": 999}]
        view["history_events"][0]["purchased_items"] = []
        self.assertNotIn("item:999", self.reference_map(self.context, view))

    def test_query_candidate_snapshot_aliases_keep_their_fact_kinds(self):
        mapping = self.reference_map(self.context)
        expected = {"query": {"query"}, "item:4": {"product", "background"},
                    "item:9": {"background"}, "item:99": {"history"}}
        for alias, kinds in expected.items():
            self.assertEqual({self.context["facts"][ref]["kind"] for ref in mapping[alias]},
                             kinds)

    def test_visible_history_only_product_passes_end_to_end(self):
        self.assertTrue(check_evidence(self.record)["accepted"])

    def test_history_actor_and_strict_cutoff_are_still_checked(self):
        for mutation in ("actor", "time"):
            bad = deepcopy(self.record)
            fact = bad["evidence_context"]["facts"][self.history_refs["purchased_items"]]
            if mutation == "actor":
                fact["actor_id"] = 999
            else:
                fact["time_index"] = self.context["history_cutoff_exclusive"]
            checked = check_evidence(bad)
            self.assertFalse(checked["accepted"])
            self.assertIn("actor" if mutation == "actor" else "non-prior", checked["detail"])

    def test_query_with_added_text_is_still_an_illegal_alias(self):
        bad = deepcopy(self.record)
        bad["rationale"]["evidence_refs"]["stimulus"] = ["query: SECRET TARGET"]
        self.sync_rationale(bad)
        checked = check_evidence(bad)
        self.assertFalse(checked["accepted"])
        self.assertEqual(checked["detail"], "Unknown readable evidence reference")

    def test_unshown_product_is_rejected_end_to_end(self):
        bad = deepcopy(self.record)
        bad["rationale"]["evidence_refs"]["knowledge"] = ["item:999"]
        self.sync_rationale(bad)
        self.assertFalse(check_evidence(bad)["accepted"])


class CompactBudgetedTests(unittest.TestCase):
    def test_new_and_saved_versions_have_distinct_strict_schemas(self):
        from agent_simulation.agents.agentic import teacher_output
        from agent_simulation.evaluation.customer_readable import ekb_version
        current = binding("C", "budgeted").initial_context()
        previous = deepcopy(current); previous["_readable_view_version"] = "customer-v2"
        action_schema = {"type": "object"}
        for ctx, compact in ((current, True), (previous, False), (binding("C").initial_context(), False)):
            schema = teacher_output([action_schema], customer_ekb=True, customer_ekb_version=ekb_version(ctx))
            r = trajectory(ctx)["rationale"]
            validate_arguments({"rationale": r, "action": {}}, schema)
            bad = deepcopy(r)
            if compact: bad["evaluation_style"] = "Unknown"
            else: bad.pop("evaluation_style")
            with self.assertRaises(ValueError):validate_arguments({"rationale": bad, "action": {}}, schema)
        self.assertIn("observed", readable_view(previous)["behavior_features"])
        self.assertNotIn("observed", readable_view(current)["behavior_features"])

    def test_order_stats_price_and_rules_are_compact_without_mutating_sidecar(self):
        ctx = binding("C", "budgeted").initial_context(); before = deepcopy(ctx)
        view = readable_view(ctx)
        self.assertEqual(list(view), [k for k in ("profile", "behavior_features", "history_events",
            "prior_interacted_products", "query", "candidate_shop", "candidate_context") if k in view])
        self.assertEqual(set(view["behavior_features"]), {"history_events", "requests_with_clicks", "requests_with_purchases"})
        for p in view["candidate_context"]:
            self.assertNotIn("current_price_status", p)
            self.assertNotIn("price_raw", p["attributes"])
            self.assertTrue(p["historical_price"] == "未知" or set(p["historical_price"]) == {"price_raw", "time_index"})
        _, messages = trajectory_messages(binding("C", "budgeted"), role="customer", stage="response", theory=True)
        system = messages[0]["content"]
        for marker in ("数据说明", "任务", "解释要求", "输出与引用", "点击判断", "购买判断"):
            self.assertIn(marker, system)
        for removed in ("短列表", "snapshot when", "不能机械地选次数最多"):
            self.assertNotIn(removed, system)
        self.assertEqual(ctx, before)

    def test_compact_generation_uses_same_schema_at_decode_validate_and_check(self):
        b = binding("C", "budgeted"); t = trajectory(b.initial_context()); seen = []
        async def complete(request, call_id):
            seen.append(request)
            validate_arguments(json.loads(t["messages"][-1]["content"]), request["final_schema"])
            return deepcopy(t["messages"][-1])
        generated = asyncio.run(generate_trajectory(b, SimpleNamespace(model="fixture", seed=1, acomplete=complete),
            role="customer", actor_id=7, stage="response", record_id=11, source_split="train",
            catalog_identity="fixture", options=AgenticOptions(max_model_calls=1), sample_index=0))
        self.assertEqual(generated["status"], "ok")
        self.assertEqual(generated["rationale_schema"], "ekb-compact-v1")
        self.assertTrue(generated["evidence_quality"]["accepted"])
        self.assertNotIn("evaluation_style", generated["rationale"])
        bad = deepcopy(generated); bad["rationale"]["evaluation_style"] = "Unknown"
        bad["messages"][-1]["content"] = json.dumps({"rationale": bad["rationale"], "action": bad["final_action"]})
        self.assertFalse(check_evidence(bad)["accepted"])

    def test_compact_probability_input_keeps_rationale_and_actual_view(self):
        b = binding("C", "budgeted"); r = trajectory(b.initial_context())["rationale"]
        client = SimpleNamespace(tokenizer=TOKENIZER, model="fixture", http=Mock())
        client.http.post.side_effect = RuntimeError("captured")
        with patch("agent_simulation.evaluation.customer_filtering.prompt_tokens", return_value=[1]) as capture:
            with self.assertRaisesRegex(RuntimeError, "captured"):
                OptionPredictor(client).score(b, {"rationale": r, "trace": {"tools": []}})
        value = json.loads(capture.call_args_list[0].args[0][1]["content"])
        self.assertEqual(value["context"], readable_view(b.initial_context()))
        self.assertEqual(value["rationale"], r)
        self.assertNotIn("evaluation_style", value["rationale"])

    def test_pilot_compact_sidecar_selects_prompt_schema_and_evidence_checker(self):
        from experiments.cot_sft_pilot import decision_request, quality
        b = binding("C", "budgeted"); ctx = b.initial_context(); t = trajectory(ctx)
        case = {"role": "customer", "stage": "response", "evidence_context": ctx, "target": t["final_action"]}
        request = decision_request(case, "concise")
        validate_arguments(json.loads(t["messages"][-1]["content"]), request["final_schema"])
        self.assertIn("输出与引用", request["messages"][0]["content"])
        verdict = quality(case, t["final_action"], t["rationale"], request["messages"] + [t["messages"][-1]], "concise")
        self.assertTrue(verdict["accepted"])

    def test_compact_cot_release_keeps_schema_and_nonzero_explanation(self):
        from agent_simulation.evaluation.customer_cot import prepare_comparison
        from agent_simulation.evaluation.customer_filtering import combine_observed_sft
        raw = source()
        action = {"clicked_item_ids": [4], "purchased_item_ids": []}
        raw["response_target"] = action
        b = binding("C", "budgeted", raw=raw)
        t = trajectory(b.initial_context())
        _, prompt = trajectory_messages(b, role="customer", stage="response", theory=True)
        prompt, _, _ = initial_agentic_request(prompt, [], AgenticOptions(max_model_calls=1), omit_runtime_budget=True)
        t.update(trajectory_id="readable-teacher", source_split="train", status="ok", actor_id=7,
                 source_request_id=11, scene_id="11", dataset_manifest_sha256="fixture",
                 initial_state_id="readable-state", candidate_item_ids=[4, 5], tools=[],
                 action_mode="multi_item", target=action, prompt=prompt,
                 messages=prompt + [t["messages"][-1]])
        observed = observed_action_rows(raw, 11, "train", "fixture", policies=("full",),
                    history_token_budget=10000, tokenizer=TOKENIZER,
                    response_context_protocol="readable-v1", readable_stage="C", readable_history_policy="budgeted")
        self.assertEqual(len(combine_observed_sft([], [], observed)), 2)
        reviews = {t["trajectory_id"]: {"trajectory_id": t["trajectory_id"],
            "messages_sha256": digest(t["messages"]), "verdict": "pass",
            "reason": "Offline fixture only", "reviewer": "test"}}
        records = [{"source_split": "train", "variant": "strong", "trajectory": t}]
        direct, cot, report, _, _ = prepare_comparison(records, observed, reviews)
        self.assertEqual(report["rationale_scenes"], 1)
        self.assertEqual(cot[-1]["messages"], t["messages"])
        self.assertEqual(direct[-1]["messages"][1:-1], cot[-1]["messages"][1:-1])

        self.assertNotIn("evaluation_style", json.loads(cot[-1]["messages"][-1]["content"])["rationale"])
