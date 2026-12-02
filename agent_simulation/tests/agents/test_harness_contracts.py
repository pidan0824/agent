"""Regressions for final prompt capacity, action scope and rebuild dependencies."""
import asyncio
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from agent_simulation.agents.customer import CustomerAgent
from agent_simulation.agents.schemas import ArgumentValidationError
from agent_simulation.environment.batching import response_batches
from agent_simulation.inference import requests as capacity
from agent_simulation.tests.agents.test_shared_decision_context import customer_state
from agent_simulation.tests.fixtures import ScriptedModel, TokenizerFixture, answer


def state_with_two_items():
    state = customer_state()
    state["displayed_items"].append(dict(item_id=2, item_title="帆布板鞋", price_raw=1990))
    return state


def agent_with(replies, style="direct"):
    agent = object.__new__(CustomerAgent)
    agent.runtime = SimpleNamespace(revision=0)
    agent.model = ScriptedModel(replies)
    agent.tokenizer = TokenizerFixture()
    agent.response_style = style
    agent.agentic_model = None
    agent.response_concurrency = 1
    return agent


class HarnessContractsTests(unittest.TestCase):
    def test_cot_batches_fit_final_requests_and_preserve_all_candidates(self):
        state = state_with_two_items()
        state["response_action_mode"] = "multi_item"
        for item in state["displayed_items"]:
            item["item_title"] += "轻便透气板鞋" * 200
        original = deepcopy(state)
        agent = agent_with([], style="cot")
        prompt = response_batches(state, agent.tokenizer)[0][1]
        budget = len(capacity.prompt_tokens(prompt, [], agent.tokenizer))
        with patch.dict(capacity._MODEL_POLICY, {"context_limit": budget + 2048}):
            direct = response_batches(state, agent.tokenizer)
            self.assertEqual(len(direct), 1)
            batches = response_batches(state, agent.tokenizer, response_style="cot")
            self.assertEqual(len(batches), 2)
            self.assertEqual([p for b, _ in batches for p in b["displayed_items"]], state["displayed_items"])
            for batch, messages in batches:
                request, count = agent.prepare_request(messages, [], "response", role="customer",
                    displayed_ids=[p["item_id"] for p in batch["displayed_items"]])
                self.assertLessEqual(count, budget)
                self.assertEqual(request["messages"][1:], messages[1:])
        self.assertEqual(state, original)

    def test_teacher_appendix_reserve_preserves_candidates_and_fits_condition(self):
        import json
        from experiments.shared_context import teacher_input_reserve
        from agent_simulation.agents.context.requests import freeze_request
        from agent_simulation.agents.prompts.rationale import conditioned_instruction
        state=state_with_two_items()
        state['response_action_mode']='multi_item'
        for item in state['displayed_items']:item['item_title']+='轻便透气板鞋'*200
        tokenizer=TokenizerFixture()
        plain=response_batches(state,tokenizer,response_style='cot')[0][1]
        full=freeze_request(state,stage='response',messages=plain,style='cot')['messages']
        budget=len(capacity.prompt_tokens(full,[],tokenizer))
        reserve=teacher_input_reserve(tokenizer,512)
        with patch.dict(capacity._MODEL_POLICY,{'context_limit':budget+2048}):
            batches=response_batches(state,tokenizer,response_style='cot',reserved_input_tokens=reserve)
            self.assertEqual(len(batches),2)
            self.assertEqual([p['item_id'] for b,_ in batches for p in b['displayed_items']],[1,2])
            for batch,messages in batches:
                request=freeze_request(batch,stage='response',messages=messages,style='cot')
                action={'clicked_item_ids':[p['item_id'] for p in batch['displayed_items']],'purchased_item_ids':[]}
                request['messages'].append({'role':'user','content':conditioned_instruction(json.dumps(action),'response')})
                self.assertLessEqual(len(capacity.prompt_tokens(request['messages'],[],tokenizer)),budget)

    def test_single_item_rejects_multiple_items_from_custom_model(self):
        state = state_with_two_items()
        action = {"clicked_item_ids": [1, 2], "purchased_item_ids": []}
        agent = agent_with([answer(action)])
        run = dict(id="single", role="customer", model_calls=[])
        with self.assertRaises(ArgumentValidationError):
            asyncio.run(agent._stage(run, "response", state=state))
        state["response_action_mode"] = "multi_item"
        agent = agent_with([answer(action)])
        self.assertEqual(asyncio.run(agent._stage(
            dict(id="multi", role="customer", model_calls=[]), "response", state=state)), action)

    def test_single_item_applies_across_batches(self):
        state = state_with_two_items()
        agent = agent_with([answer({"clicked_item_ids": [i], "purchased_item_ids": []}) for i in (1, 2)])
        batches = []
        for item in state["displayed_items"]:
            batches.extend(response_batches({**state, "displayed_items": [item]}, agent.tokenizer))
        agent._response_inputs = lambda *a, **kw: batches
        run = dict(id="merged", role="customer", actor=7, model_calls=[],
                   displayed_list={"request_id": "fixture", "displayed_items": state["displayed_items"]})
        with self.assertRaises(ArgumentValidationError):
            asyncio.run(agent.choose_response(run))
        self.assertNotIn("result", run)

    def test_base_rebuild_needs_only_used_sources(self):
        from experiments.freeze_customer_shortlists import source_fingerprints
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "base/fit").mkdir(parents=True)
            (root / "catalog").mkdir()
            for name in ("plan.json", "policy.json", "recall.json", "catalog/manifest.json",
                         "base/manifest.json", "base/fit/manifest.json", "base/fit/scenes.jsonl"):
                (root / name).write_text("{}")
            args = SimpleNamespace(plan=root/"plan.json", policy=root/"policy.json",
                recall_policy=root/"recall.json", catalog=root/"catalog", base_release=root/"base",
                source=root/"removed-source.jsonl", selection=root/"removed-selection.parquet")
            fingerprints = source_fingerprints(args, ["fit"])
            self.assertIn(str(root/"base/manifest.json"), fingerprints)
            self.assertNotIn(str(args.source), fingerprints)
            self.assertNotIn(str(args.selection), fingerprints)
            args.base_release = None
            with self.assertRaises(ValueError):
                source_fingerprints(args, ["fit"])


class RemovedScorerEntryTests(unittest.TestCase):
    def test_removed_scorer_options_fail_explicitly(self):
        from contextlib import redirect_stderr
        import io
        from agent_simulation.simulation.run import parser
        flags = ("--customer-click-ranker-served-model", "--customer-click-threshold",
                 "--customer-purchase-ranker-served-model", "--customer-purchase-threshold")
        for flag in flags:
            with self.subTest(flag=flag):
                error = io.StringIO()
                with redirect_stderr(error), self.assertRaises(SystemExit) as raised:
                    parser().parse_args(["--catalog", "fixture", "--model", "fixture", "--output", "fixture", "--customers", "7", flag, "old"])
                self.assertEqual(raised.exception.code, 2)
                self.assertIn("unrecognized arguments", error.getvalue())
