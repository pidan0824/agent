"""Semantic slate metrics and bounded stage contexts."""

from copy import deepcopy
import unittest
from agent_simulation.platform.slate_features import SlateFeatures
from agent_simulation.platform.slate import SlateBandit
from agent_simulation.platform.pipeline import RecommendationPipeline
from agent_simulation.platform.slate_rewards import settled_reward
from agent_simulation.platform.slate_metrics import summarize_slates
from agent_simulation.tests.platform.test_slate import context, config, ranked, vectors


class SemanticSlateTests(unittest.TestCase):
    def test_semantic_diversity_is_order_invariant_and_no_first_item_bonus(self):
        ctx = {**context(), "history_categories": []}
        f = SlateFeatures(ctx, ranked(), vectors([1, 2, 3]), [1.0, 0.0])
        self.assertEqual(f.diversity([]), 0)
        self.assertEqual(f.diversity([0]), 0)
        self.assertEqual(f.diversity([0, 1]), 0)
        self.assertAlmostEqual(f.diversity([0, 2]), 0.5)
        self.assertAlmostEqual(f.diversity([0, 1, 2]), f.diversity([2, 0, 1]))
        self.assertAlmostEqual(f.diversity([0, 1, 2]), 1 / 3)

    def test_marginal_metrics_telescope_and_cumulative_exposure_is_comparable(self):
        p = SlateBandit(config())
        state = p.set_profile(p.initial_state(), "fairness")
        ctx = {**context(), "history_categories": []}
        records = []
        for _ in range(3):
            ids, trace, state = p.select(
                ctx,
                ranked(),
                2,
                state,
                embeddings=vectors([1, 2, 3]),
                query_embedding=[1.0, 0.0],
            )
            self.assertTrue(trace["fairness_applicable"])
            record = settled_reward(
                trace, dict(clicked_item_ids=[], purchased_item_ids=ids[:1])
            )
            for key in ["diversity", "fairness", "relevance"]:
                self.assertAlmostEqual(
                    sum(r["marginal_rewards"][key] for r in trace["selected"]),
                    record["reward_vector"][key],
                )
            records.append(record)
        report = summarize_slates(records)
        self.assertEqual(report["clicked_count"], 0)
        self.assertEqual(report["viewed_count"], 3)
        self.assertEqual(report["purchased_count"], 3)
        self.assertEqual(report["purchase_request_rate"], 1)
        self.assertEqual(report["purchase_value_raw_proxy"], 300)
        self.assertEqual(report["fairness_applicable_requests"], 3)
        for seller, value in state["exposure"].items():
            self.assertAlmostEqual(report["discounted_exposure"][int(seller)], value)
        for seller, value in state["target_exposure"].items():
            self.assertAlmostEqual(report["target_exposure"][int(seller)], value)
        # One eligible seller cannot establish cross-seller fairness.
        for product in ctx["products"].values():
            product["seller_id"] = 10
        _, trace, _ = p.select(
            ctx,
            ranked(),
            2,
            p.initial_state(),
            embeddings=vectors([1, 2, 3]),
            query_embedding=[1.0, 0.0],
        )
        record = settled_reward(trace, dict(clicked_item_ids=[], purchased_item_ids=[]))
        self.assertFalse(record["fairness_applicable"])
        self.assertEqual(record["reward_vector"]["fairness"], 0)
        self.assertIsNone(summarize_slates([record])["exposure_target_total_variation"])
        mixed = summarize_slates([*records, record])
        self.assertAlmostEqual(
            mixed["exposure_target_total_variation"],
            report["exposure_target_total_variation"],
        )

    def test_value_requires_prices_only_when_weighted(self):
        ctx = {**context(), "history_categories": []}
        ctx["active_prices"]["1"]["price_raw"] = None
        p = SlateBandit(config())
        state = p.set_profile(p.initial_state(), "value")
        with self.assertRaisesRegex(ValueError, "known candidate prices"):
            p.select(
                ctx,
                ranked(),
                2,
                state,
                embeddings=vectors([1, 2, 3]),
                query_embedding=[1.0, 0.0],
            )
        _, trace, _ = p.select(
            ctx,
            ranked(),
            2,
            p.initial_state(),
            embeddings=vectors([1, 2, 3]),
            query_embedding=[1.0, 0.0],
        )
        self.assertEqual(trace["profile"], "conversion")

    def test_portfolio_value_zero_handles_missing_quotes(self):
        ctx = {**context(), "history_categories": []}
        ctx["active_prices"]["1"]["price_raw"] = None
        policy = SlateBandit(config())
        features = SlateFeatures(ctx, ranked(), vectors([1, 2, 3]), [1.0, 0.0])
        state = policy.initial_state()
        action, estimates = policy.choose_portfolio(
            state["predictor"],
            features,
            [[1, 2], [2, 3]],
            state,
            policy.config["profiles"]["conversion"],
        )
        self.assertIn(action, [0, 1])
        self.assertTrue(
            all(__import__("math").isfinite(row["score"]) for row in estimates)
        )
        with self.assertRaisesRegex(ValueError, "known candidate prices"):
            policy.choose_portfolio(
                state["predictor"],
                features,
                [[1, 2]],
                state,
                policy.config["profiles"]["value"],
            )

    def test_stages_receive_scoped_detached_inputs_and_outside_history_category(self):
        ctx = context()
        ctx["recently_clicked_item_ids"] = [900, 901]
        original = deepcopy(ctx)

        def recall(stage, n):
            self.assertNotIn("products", stage)
            self.assertNotIn("active_prices", stage)
            self.assertEqual(stage["market_item_ids"], [1, 2, 3])
            stage["recently_clicked_item_ids"].clear()
            return [{"item_id": 1}, {"item_id": 3}]

        class Ranking:
            history_limit = 1

            def __call__(inner, stage, ids):
                self.assertNotIn("products", stage)
                self.assertNotIn("market_item_ids", stage)
                self.assertEqual(stage["recently_clicked_item_ids"], [901])
                return [0.9, 0.7]

            def history_categories(inner, ids):
                self.assertEqual(ids, [901])
                return [8]

        def rerank(stage, ranked, k):
            self.assertEqual(set(stage["products"]), {"1", "3"})
            self.assertEqual(set(stage["active_prices"]), {"1", "3"})
            self.assertEqual(stage["history_categories"], [8])
            stage["products"]["1"]["item_title"] = "changed"
            return [1, 3]

        p = RecommendationPipeline(
            recall, Ranking(), identity="test", rerank=rerank, reranker_id="scoped"
        )
        p.search(ctx, 2, 2)
        self.assertEqual(ctx, original)


if __name__ == "__main__":
    unittest.main()
