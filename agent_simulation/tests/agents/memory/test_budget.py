"""Memory rendering keeps all source cards and product fields within budget."""

from copy import deepcopy
import json
from types import SimpleNamespace
import unittest

from agent_simulation.agents.memory.protocol import prepare
from agent_simulation.agents.memory.reflection import SummaryGenerator
from agent_simulation.agents.prompts.context_format import unpack
from agent_simulation.inference.requests import (
    ContextCapacityError,
    prompt_tokens,
    input_token_budget,
)
from agent_simulation.tests.fixtures import TokenizerFixture


class MemoryBudgetTests(unittest.TestCase):
    def test_full_shop_is_encoded_losslessly_before_capacity_check(self):
        payload = {
            "actor_role": "seller",
            "profile": {
                "seller_id": 1,
                "products": [
                    {
                        "item_id": i,
                        "item_title": f"商品 {i}",
                        "category_level1_name": "服装",
                        "category_level2_name": "女装",
                        "category_level3_name": "外套",
                        "brand_name": "品牌",
                        "seller_name": "店铺",
                    }
                    for i in range(600)
                ],
            },
            "experiences": [
                {
                    "source_id": f"e{step}",
                    "origin": "observed",
                    "time_index": step,
                    "content": [
                        {
                            "item_id": i,
                            "price_raw": 100,
                            "price_status": "observed",
                            "exposure_records": 2,
                            "click_records": 1,
                            "purchase_records": 0,
                        }
                        for i in range(60)
                    ],
                }
                for step in range(10)
            ],
            "new_evidence_ids": [f"e{step}" for step in range(10)],
            "previous_long_term_memory": [],
        }
        original = deepcopy(payload)
        visible, _, _ = prepare(payload)
        tokenizer = TokenizerFixture()
        uncompressed = [
            {"role": "system", "content": "Reflect"},
            {"role": "user", "content": json.dumps(visible, ensure_ascii=False)},
        ]
        self.assertGreater(len(prompt_tokens(uncompressed, [], tokenizer)), input_token_budget())
        calls = []

        def complete(request, **kwargs):
            calls.append(request)
            return {"role": "assistant", "content": '{"action":"no_update"}', "tool_calls": []}

        model = SimpleNamespace(tokenizer=tokenizer, max_new_tokens=2048, complete=complete)
        messages = [
            uncompressed[0],
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ]
        SummaryGenerator(model)(messages)
        self.assertEqual(unpack(json.loads(calls[0]["messages"][1]["content"])), visible)
        self.assertEqual(payload, original)
        self.assertLessEqual(
            len(prompt_tokens(calls[0]["messages"], [], tokenizer)), input_token_budget()
        )

    def test_remaining_overflow_is_visible_and_does_not_call_model(self):
        payload = {
            "actor_role": "seller",
            "profile": {"notes": "x" * 200000},
            "experiences": [],
            "new_evidence_ids": [],
            "previous_long_term_memory": [],
        }
        calls = []
        model = SimpleNamespace(
            tokenizer=TokenizerFixture(),
            max_new_tokens=2048,
            complete=lambda *a, **k: calls.append(a),
        )
        with self.assertRaises(ContextCapacityError):
            SummaryGenerator(model)(
                [
                    {"role": "system", "content": "Reflect"},
                    {"role": "user", "content": json.dumps(payload)},
                ]
            )
        self.assertEqual(calls, [])


if __name__ == "__main__":
    unittest.main()
