"""Train/runtime text parity and supervised-score routing, without a GPU fixture."""

import unittest
import numpy as np
from agent_simulation.platform.relevance import product_text
from agent_simulation.platform.pipeline import RecommendationPipeline
from agent_simulation.platform.slate_features import SlateFeatures
from agent_simulation.tests.platform.test_slate import context, ranked, vectors


class SupervisedRelevanceTests(unittest.TestCase):
    def test_runtime_fields_have_same_text_order_as_projected_training(self):
        self.assertEqual(
            product_text(
                dict(
                    item_title="杯",
                    brand_name="品牌",
                    seller_name="店",
                    attr_value="not available at runtime",
                )
            ),
            "杯; 品牌; 店",
        )

    def test_supervised_score_changes_relevance_not_diversity_or_recall(self):
        ctx = {**context(), "query": "fixture", "history_categories": []}
        rows = ranked()
        before = SlateFeatures(ctx, rows, vectors([1, 2, 3]), [1.0, 0.0])

        class Scorer:
            identity = "trained-fixture"

            def __call__(self, query, products):
                self_products = {p["item_id"] for p in products}
                assert self_products == {1, 2, 3}
                return np.array([0.1, 0.9, 0.3])

        pipeline = RecommendationPipeline(
            lambda c, n: [{"item_id": i} for i in [1, 2, 3]],
            lambda c, ids: [0.9, 0.8, 0.7],
            identity="fixture",
            relevance_scorer=Scorer(),
        )
        _, trace = pipeline.search(ctx, 3, 2)
        after = SlateFeatures(ctx, trace["ranking"], vectors([1, 2, 3]), [1.0, 0.0])
        self.assertEqual(after.relevance_model, "trained-fixture")
        np.testing.assert_allclose(after.relevance, [0.1, 0.9, 0.3])
        np.testing.assert_allclose(after.distance, before.distance)
        self.assertEqual([r["item_id"] for r in trace["ranking"]], [1, 2, 3])
