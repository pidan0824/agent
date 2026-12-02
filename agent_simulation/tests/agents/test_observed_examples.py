"""Demonstration isolation and shared-request integration."""
from copy import deepcopy
import json
import os
import unittest
from unittest.mock import patch

from agent_simulation.agents.context.requests import freeze_request, with_rationale, context_digest
from agent_simulation.agents.prompts.observed_examples import response_example_block, _records
from agent_simulation.tests.agents.test_shared_decision_context import customer_state

class ObservedExamplesTests(unittest.TestCase):
    def test_response_examples_preserve_facts_and_are_shared_with_cot(self):
        state = customer_state()
        with patch.dict(os.environ, {"CUSTOMER_RESPONSE_EXAMPLES": "off"}):
            baseline = freeze_request(state, stage="response")
        with patch.dict(os.environ, {"CUSTOMER_RESPONSE_EXAMPLES": "observed-v1"}):
            direct = freeze_request(state, stage="response")
            cot = with_rationale(direct, "response")
            block = response_example_block(state)
            query_state = deepcopy(state)
            for key in ("query", "displayed_items", "response_action_mode"):
                query_state.pop(key, None)
            query = freeze_request(query_state, stage="query")
        self.assertTrue(block)
        self.assertIn(block, direct["messages"][0]["content"])
        self.assertIn(block, cot["messages"][0]["content"])
        self.assertNotIn("Independent observed examples", query["messages"][0]["content"])
        self.assertEqual(direct["messages"][1], baseline["messages"][1])
        self.assertEqual(context_digest(cot["messages"]), context_digest(baseline["messages"]))
        self.assertEqual(cot["final_schema"]["properties"]["action"], direct["final_schema"])

    @patch.dict(os.environ, {"CUSTOMER_RESPONSE_EXAMPLES": "observed-v1"})
    def test_same_actor_and_current_offer_examples_are_excluded(self):
        record = _records()[0]
        serialized = json.dumps(record["example"], ensure_ascii=False, separators=(",", ":"))
        own_actor = {"profile": {"user_id": record["actor_id"]}, "displayed_items": []}
        overlapping_offer = {"profile": {"user_id": -1},
                             "displayed_items": [{"item_id": record["offer_ids"][0]}]}
        self.assertNotIn(serialized, response_example_block(own_actor))
        self.assertNotIn(serialized, response_example_block(overlapping_offer))
        independent = {"profile": {"user_id": -1}, "displayed_items": []}
        self.assertIn(serialized, response_example_block(independent))
        all_offers = {"displayed_items": [{"item_id": i} for row in _records() for i in row["offer_ids"]]}
        self.assertEqual(response_example_block(all_offers), "")

    @patch.dict(os.environ, {"CUSTOMER_RESPONSE_EXAMPLES": "observed-v1"})
    def test_batches_exclude_overlap_from_the_whole_request(self):
        from agent_simulation.environment.batching import response_batches
        from agent_simulation.tests.fixtures import DisplayBudgetTokenizer
        state = customer_state()
        original = deepcopy(state)
        record = _records()[0]
        state["displayed_items"].append({**state["displayed_items"][0],
                                         "item_id": record["offer_ids"][0]})
        expected = response_example_block(state)
        batches = response_batches(state, DisplayBudgetTokenizer(1))
        self.assertEqual(len(batches), 2)
        for view, prompt in batches:
            self.assertIn(expected, prompt[0]["content"])
            serialized = json.dumps(record["example"], ensure_ascii=False, separators=(",", ":"))
            self.assertNotIn(serialized, prompt[0]["content"])
            cot = with_rationale(freeze_request(view, stage="response", messages=prompt), "response")
            self.assertIn(expected, cot["messages"][0]["content"])
        self.assertNotIn("candidate_batch", state)
        self.assertEqual(state["displayed_items"][0], original["displayed_items"][0])

    def test_example_tokens_count_toward_input_budget(self):
        from agent_simulation.environment.batching import response_batches
        from agent_simulation.inference.requests import ContextCapacityError, prompt_tokens
        from agent_simulation.tests.fixtures import TokenizerFixture
        state, tokenizer = customer_state(), TokenizerFixture()
        with patch.dict(os.environ, {"CUSTOMER_RESPONSE_EXAMPLES": "off"}):
            baseline = response_batches(state, tokenizer)[0][1]
            budget = len(prompt_tokens(baseline, [], tokenizer))
        with patch("agent_simulation.environment.batching.input_token_budget", return_value=budget):
            with patch.dict(os.environ, {"CUSTOMER_RESPONSE_EXAMPLES": "off"}):
                self.assertEqual(len(response_batches(state, tokenizer)), 1)
            with patch.dict(os.environ, {"CUSTOMER_RESPONSE_EXAMPLES": "observed-v1"}):
                with self.assertRaises(ContextCapacityError):
                    response_batches(state, tokenizer)

    def test_default_off_has_no_extra_context(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(response_example_block(customer_state()), "")

if __name__ == "__main__":
    unittest.main()
