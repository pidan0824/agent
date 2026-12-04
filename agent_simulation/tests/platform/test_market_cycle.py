"""Two Customers and responsive Seller share one market ledger and receipt path."""

from copy import deepcopy
import json
import numpy as np
import unittest

from agent_simulation.data.catalog import DataRepository
from agent_simulation.platform.pipeline import RecommendationPipeline
from agent_simulation.platform.slate_rl import SlateMarketCycle
from agent_simulation.platform.slate import SlateBandit
from agent_simulation.platform.slate_metrics import summarize_slates
from agent_simulation.tests.data.fixtures import CatalogFixture
from agent_simulation.tests.fixtures import (
    ScriptedModel,
    TokenizerFixture,
    answer,
    keep_prices,
)
from agent_simulation.tests.platform.test_slate import config


class Ranking:
    history_limit = 20

    def __call__(self, context, ids):
        return [0.9 - 0.1 * i for i in range(len(ids))]

    def history_categories(self, ids):
        return [1 for _ in ids]

    def item_vectors(self, ids):
        return np.array([{1: [1.0, 0.0], 2: [0.8, 0.2], 3: [0.0, 1.0]}[i] for i in ids])

    def query_embedding(self, query):
        return np.array([1.0, 0.0])


class MarketCycleTests(CatalogFixture, unittest.TestCase):
    def test_users_prices_and_fairness_share_cycle_and_candidate_bank(self):
        c = self.catalog.connection
        c.execute(
            "CREATE TEMP TABLE cycle_users AS SELECT * FROM users UNION ALL "
            "SELECT 2 AS user_id,* EXCLUDE(user_id) FROM users"
        )
        c.execute("CREATE OR REPLACE TEMP VIEW users AS SELECT * FROM cycle_users")

        price_calls = []

        def price(request, call_id):
            prices = keep_prices(request)
            price_calls.append(request)
            if len(price_calls) > 1:
                for row in prices["prices"]:
                    row["price_raw"] = 80.0
            return answer(prices)

        model = ScriptedModel(
            [
                price,
                answer(dict(clicked_item_ids=[1], purchased_item_ids=[])),
                answer(dict(clicked_item_ids=[3], purchased_item_ids=[])),
                price,
                answer(dict(query="痘痘贴")),
                answer(dict(clicked_item_ids=[1], purchased_item_ids=[1])),
                answer(dict(action="exit")),
            ]
        )
        model.tokenizer = TokenizerFixture()
        pipeline = RecommendationPipeline(
            lambda context, n: [{"item_id": i} for i in [1, 2, 3]],
            Ranking(),
            identity="fixture",
        )
        cycle = SlateMarketCycle(
            root=self.root / "cycle",
            data=DataRepository(c, self.cfg, 4),
            catalog=self.catalog,
            market_ids=[1, 2, 3],
            pipeline=pipeline,
            model=model,
            weights=config()["profiles"]["conversion"],
            horizon=2,
            top_k=2,
            candidate_size=3,
            action_count=6,
            active_sellers=[10],
        )
        self.addCleanup(cycle.close)
        state = cycle.reset([[1, "痘痘贴"], [2, "痘痘贴"]], "paired")
        self.assertIsNotNone(state)
        rc = cycle.runtime.catalog.connection
        rc.execute(
            "CREATE TEMP TABLE cycle_users AS SELECT * FROM users UNION ALL "
            "SELECT 2 AS user_id,* EXCLUDE(user_id) FROM users"
        )
        rc.execute("CREATE OR REPLACE TEMP VIEW users AS SELECT * FROM cycle_users")
        bandit = SlateBandit(config())
        original = deepcopy(cycle.runtime.snapshot()["platform_state"])
        selected, scores = bandit.choose_portfolio(
            bandit.predictor.initial_state(),
            cycle.features,
            cycle.bank,
            original,
            cycle.weights,
        )
        self.assertEqual(len(scores), len(cycle.bank))
        self.assertEqual(original, cycle.runtime.snapshot()["platform_state"])
        self.assertIn(selected, range(6))
        # Choose known legal lists so mock actions are bound to actual displays.
        cycle.step(next(i for i, slate in enumerate(cycle.bank) if slate == [1, 2]))
        first = cycle.runtime.snapshot()["platform_state"]
        self.assertEqual(first["settled_requests"], 1)
        self.assertEqual(cycle.actor, 2)
        cycle.step(next(i for i, slate in enumerate(cycle.bank) if slate == [3, 2]))
        second = cycle.runtime.snapshot()["platform_state"]
        self.assertEqual(second["settled_requests"], 2)
        self.assertEqual(cycle.actor, 1)
        self.assertGreater(
            second["exposure_budget_total"], first["exposure_budget_total"]
        )
        self.assertEqual(
            cycle.runtime.snapshot()["active_prices"]["1"]["price_raw"], 80.0
        )
        _, _, done, _ = cycle.step(
            next(i for i, slate in enumerate(cycle.bank) if slate == [1, 2])
        )
        self.assertTrue(done)
        final = cycle.runtime.snapshot()
        self.assertEqual(final["clock"]["tick"], 2)
        self.assertEqual(final["platform_state"]["settled_requests"], 3)
        self.assertEqual({r["record"]["customer_id"] for r in cycle.rows}, {1, 2})
        report = summarize_slates([r["record"] for r in cycle.rows])
        self.assertEqual(report["settled_requests"], 3)
        self.assertAlmostEqual(
            sum(report["discounted_exposure"].values()),
            final["platform_state"]["exposure_budget_total"],
        )
        receipts = [
            json.loads(r[0])["platform_update"]["slate_reward"]
            for r in cycle.runtime.db.execute(
                "SELECT result FROM calls WHERE name='submit_response' AND error IS NULL"
            )
        ]
        self.assertEqual(receipts, [r["record"] for r in cycle.rows])
