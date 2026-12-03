"""Behavioral and transactional checks for online slate reranking."""

from copy import deepcopy
import json
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np

from agent_simulation.platform.reward_model import LinearRewards
from agent_simulation.platform.slate_rewards import export_slate_rewards
from agent_simulation.platform.slate import SlateBandit
from agent_simulation.platform.pipeline import RecommendationPipeline
from agent_simulation.environment.market import MarketEnvironment
from agent_simulation.tests.fixtures import MarketFixture


def vectors(ids):
    return np.asarray(
        [{1: [1.0, 0.0], 2: [1.0, 0.0], 3: [0.0, 1.0], 4: [0.0, 1.0]}[i] for i in ids]
    ).reshape(-1, 2)


class FixturePolicy(SlateBandit):
    def select(self, ctx, ranked, top_k, state, **kwargs):
        return super().select(
            {**ctx, "history_categories": []},
            ranked,
            top_k,
            state,
            embeddings=kwargs.get("embeddings", vectors([r["item_id"] for r in ranked])),
            query_embedding=kwargs.get("query_embedding", [1.0, 0.0]),
        )


def config():
    return json.loads(Path("configs/platform_rerank.json").read_text())


def context():
    products = [
        dict(item_id=1, seller_id=10, item_title="白色纯棉短袖T恤", category_level3_id=1),
        dict(item_id=2, seller_id=10, item_title="白色纯棉短袖T恤", category_level3_id=1),
        dict(item_id=3, seller_id=20, item_title="蓝色亚麻衬衫", category_level3_id=2),
    ]
    return dict(
        query="短袖",
        market_item_ids=[1, 2, 3],
        recently_clicked_item_ids=[],
        products={str(p["item_id"]): p for p in products},
        active_prices={str(p["item_id"]): dict(price_raw=100) for p in products},
    )


def ranked():
    return [dict(item_id=i, ranking_score=s) for i, s in [(1, 0.9), (2, 0.85), (3, 0.7)]]


class LinearRewardTests(unittest.TestCase):
    def test_incremental_update_matches_batch_and_reduces_uncertainty(self):
        model = LinearRewards([[0.1, 0.05], [0.2, 0.01]], 1.0)
        initial = model.initial_state()
        x = [[1.0, 0.2], [1.0, 0.8]]
        y = [[1.0, 0.0], [0.0, 1.0]]
        batch = model.update(initial, x, y)
        sequential = model.update(model.update(initial, x[:1], y[:1]), x[1:], y[1:])
        np.testing.assert_allclose(batch["gram"], sequential["gram"])
        np.testing.assert_allclose(batch["residual"], sequential["residual"])
        prior_mean, prior_radius = model.predict(initial, x)
        mean, radius = model.predict(batch, x)
        self.assertTrue(np.all(radius < prior_radius))
        self.assertFalse(np.allclose(mean, prior_mean))
        self.assertEqual(initial, model.initial_state())
        with self.assertRaises(ValueError):
            model.update(initial, x, [[2.0, 0.0], [0.0, 1.0]])


class SlateTests(unittest.TestCase):
    def policy(self, profiles):
        cfg = config()
        cfg.update(profiles=profiles, default_profile=next(iter(profiles)), exploration=0.0)
        return FixturePolicy(cfg)

    def test_profiles_change_list_and_selected_prefix_changes_marginal_score(self):
        policy = self.policy(
            dict(
                click=dict(click=1.0, purchase=0.0, diversity=0.0, fairness=0.0),
                varied=dict(click=0.2, purchase=0.0, diversity=0.8, fairness=0.0),
            )
        )
        state = policy.initial_state()
        first, trace, _ = policy.select(context(), ranked(), 2, state)
        self.assertEqual(first, [1, 2])
        second, diverse, _ = policy.select(
            context(), ranked(), 2, policy.set_profile(state, "varied")
        )
        self.assertEqual(second, [1, 3])
        self.assertEqual(trace["selected"][1]["marginal_rewards"]["diversity"], 0.0)
        self.assertGreater(diverse["selected"][1]["marginal_rewards"]["diversity"], 0.0)
        self.assertEqual(state, policy.initial_state())

    def test_feedback_changes_decisions_without_retraining_per_profile(self):
        policy = self.policy(dict(click=dict(click=1.0, purchase=0.0, diversity=0.0, fairness=0.0)))
        state = policy.initial_state()
        ids, trace, state = policy.select(context(), ranked(), 3, state)
        before = state["predictor"]["observations"]
        for _ in range(20):
            state, _ = policy.observe(
                state, trace, dict(clicked_item_ids=[3], purchased_item_ids=[])
            )
        ids, _, _ = policy.select(context(), ranked(), 1, state)
        self.assertEqual(ids, [3])
        self.assertEqual(state["predictor"]["observations"], before + 60)

    def test_cumulative_fairness_and_opportunity_only_use_eligible_sellers(self):
        policy = self.policy(dict(fair=dict(click=0.0, purchase=0.0, diversity=0.0, fairness=1.0)))
        state = policy.initial_state()
        choices = []
        for _ in range(4):
            ids, _, state = policy.select(context(), ranked(), 1, state)
            choices.append(ids[0])
        self.assertEqual(choices, [1, 3, 1, 3])
        self.assertEqual(state["exposure"], {"10": 2.0, "20": 2.0})
        self.assertEqual(state["target_exposure"], {"10": 2.0, "20": 2.0})
        self.assertEqual(state["predictor"]["observations"], 0)

    def test_empty_recall_and_unknown_configuration_remain_explicit(self):
        policy = FixturePolicy(config())
        state = policy.initial_state()
        ids, trace, state = policy.select(context(), [], 2, state)
        self.assertEqual(ids, [])
        state, receipt = policy.observe(
            state, trace, dict(clicked_item_ids=[], purchased_item_ids=[])
        )
        self.assertEqual(receipt["observations"], 0)
        self.assertEqual(
            receipt["slate_reward"]["reward_vector"],
            dict(click=0.0, purchase=0.0, diversity=0.0, fairness=0.0, relevance=0.0, value=0.0),
        )
        self.assertEqual(receipt["slate_reward"]["weighted_reward"], 0.0)
        self.assertEqual(state["exposure"], {})
        for change in [
            dict(exploration=-1),
            dict(default_profile="missing"),
            dict(unused_flag=True),
        ]:
            with self.assertRaises(ValueError):
                SlateBandit({**config(), **change})


class OnlineMarketTests(MarketFixture, unittest.TestCase):
    def bind(self):
        policy = FixturePolicy(config())
        pipeline = RecommendationPipeline(
            lambda context, count: [dict(item_id=i) for i in [1, 2, 3]][:count],
            lambda context, ids: [{1: 0.9, 2: 0.8, 3: 0.6}[i] for i in ids],
            identity="fixture:online",
            online_policy=policy,
            candidate_vectors=vectors,
            query_vector=lambda _: [1.0, 0.0],
        )
        self.runtime.close()
        self.path.unlink()
        self.runtime = MarketEnvironment.create(
            self.path,
            self.data,
            [1, 2, 3, 4],
            {7: [], 8: []},
            top_k=2,
            search_config=dict(
                backend="kuaisearch",
                candidate_size=3,
                pipeline_id=pipeline.identity,
                reranker_id=pipeline.reranker_id,
            ),
            search_pipeline=pipeline,
        )
        return pipeline

    def search(self, actor=7):
        return self.runtime.execute("customer", actor, "search_products", dict(query="杯子"))

    def test_display_and_feedback_resume_with_frozen_features_and_profile(self):
        pipeline = self.bind()
        listing = self.search()
        decision = listing["platform_trace"]["online_decision"]
        shown = [p["item_id"] for p in listing["displayed_items"]]
        before = self.runtime.snapshot()["platform_state"]
        self.assertEqual(before["predictor"]["observations"], 0)
        self.assertGreater(sum(before["exposure"].values()), 0)
        self.runtime.set_reward_profile("diversity")
        self.search(8)  # Advance exposure before the older request settles.
        self.runtime.execute(
            "seller", 10, "submit_prices", dict(prices=[dict(item_id=1, price_raw=999)])
        )
        self.runtime.close()
        reopened = RecommendationPipeline(
            pipeline.recall,
            pipeline.ranking,
            identity=pipeline.identity,
            online_policy=SlateBandit(config()),
            candidate_vectors=vectors,
            query_vector=lambda _: [1.0, 0.0],
        )
        self.runtime = MarketEnvironment(self.path, self.data, search_pipeline=reopened)
        action = dict(clicked_item_ids=[], purchased_item_ids=[shown[0]])
        result = self.runtime.execute(
            "customer", 7, "submit_response", action, expected_request_id=listing["request_id"]
        )
        state = self.runtime.snapshot()
        self.assertEqual(result["platform_update"]["profile_at_display"], "conversion")
        self.assertEqual(state["platform_state"]["profile"], "diversity")
        self.assertEqual(state["platform_state"]["predictor"]["observations"], 2)
        expected, _ = reopened.online_policy.observe(before, decision, action)
        self.assertEqual(state["platform_state"]["predictor"], expected["predictor"])
        self.assertEqual([r["position"] for r in state["feedback"]], [0, 1])
        record = result["platform_update"]["slate_reward"]
        self.assertEqual(record["profile"], "conversion")
        self.assertEqual(record["weights"], decision["weights"])
        self.assertEqual(record["item_ids"], shown)
        self.assertEqual(record["request_id"], listing["request_id"])
        self.assertEqual(record["customer_id"], 7)
        self.assertEqual(
            (record["clicked_count"], record["viewed_count"], record["purchased_count"]), (0, 1, 1)
        )
        expected_vector = dict(
            click=0.5,
            purchase=0.5,
            diversity=decision["diversity"],
            fairness=(decision["fairness_gap_before"] - decision["fairness_gap_after"])
            / decision["exposure_budget"],
            relevance=sum(r["semantic_relevance"] for r in decision["selected"]) / 2,
            value=decision["selected"][0]["price_raw"] / decision["value_scale_raw"],
        )
        self.assertEqual(record["reward_vector"], expected_vector)
        self.assertAlmostEqual(
            record["weighted_reward"],
            sum(decision["weights"][k] * v for k, v in expected_vector.items()),
        )
        target = self.path.with_name("slate_rewards.jsonl")
        self.assertEqual(export_slate_rewards(self.runtime.db, target), 1)
        exported = json.loads(target.read_text())
        self.assertEqual({k: v for k, v in exported.items() if k != "call_id"}, record)
        saved_export = target.read_bytes()
        frozen = deepcopy(state)
        with self.assertRaisesRegex(ValueError, "pending"):
            self.runtime.execute("customer", 7, "submit_response", action)
        self.assertEqual(self.runtime.snapshot(), frozen)
        self.assertEqual(export_slate_rewards(self.runtime.db, target), 1)
        self.assertEqual(target.read_bytes(), saved_export)

    def test_failed_search_rolls_back_exposure_and_retains_no_model_side_effect(self):
        self.bind()
        before = self.runtime.snapshot()
        with patch.object(
            self.runtime.long_term_memory, "observe_tool", side_effect=ValueError("audit failure")
        ):
            with self.assertRaisesRegex(ValueError, "audit failure"):
                self.search()
        self.assertEqual(self.runtime.snapshot(), before)
        first = self.search()
        self.assertEqual(first["platform_trace"]["online_decision"]["observations_before"], 0)
        self.assertEqual(self.runtime.snapshot()["platform_state"]["displayed_requests"], 1)
        self.assertIn(
            "audit failure",
            self.runtime.db.execute(
                "SELECT error FROM calls WHERE error IS NOT NULL ORDER BY id DESC LIMIT 1"
            ).fetchone()[0],
        )

    def test_staged_settlement_rolls_back_learning_when_another_response_fails(self):
        self.bind()
        a = self.search(7)
        b = self.search(8)
        before = self.runtime.snapshot()
        with self.assertRaises(ValueError):
            self.runtime.settle_customers(
                [
                    (
                        7,
                        "submit_response",
                        dict(
                            clicked_item_ids=[a["displayed_items"][0]["item_id"]],
                            purchased_item_ids=[],
                        ),
                    ),
                    (8, "submit_response", dict(clicked_item_ids=[999], purchased_item_ids=[])),
                ]
            )
        self.assertEqual(self.runtime.snapshot(), before)
        target = self.path.with_name("slate_rewards.jsonl")
        self.assertEqual(export_slate_rewards(self.runtime.db, target), 0)
        self.runtime.settle_customers(
            [
                (7, "submit_response", dict(clicked_item_ids=[], purchased_item_ids=[])),
                (8, "submit_response", dict(clicked_item_ids=[], purchased_item_ids=[])),
            ],
            request_ids={7: a["request_id"], 8: b["request_id"]},
        )
        state = self.runtime.snapshot()["platform_state"]
        self.assertEqual(state["predictor"]["observations"], 4)
        self.assertEqual(state["settled_requests"], 2)
        self.assertEqual(export_slate_rewards(self.runtime.db, target), 2)
        records = [json.loads(line) for line in target.read_text().splitlines()]
        self.assertEqual({r["request_id"] for r in records}, {a["request_id"], b["request_id"]})
        self.assertEqual({r["customer_id"] for r in records}, {7, 8})
        self.assertTrue(
            all(
                r["reward_vector"]["click"] == 0 and r["reward_vector"]["purchase"] == 0
                for r in records
            )
        )

    def test_policy_identity_and_unknown_profile_fail_without_reset(self):
        pipeline = self.bind()
        before = self.runtime.snapshot()
        with self.assertRaisesRegex(ValueError, "Unknown reward profile"):
            self.runtime.set_reward_profile("unknown")
        self.assertEqual(self.runtime.snapshot(), before)
        cfg = config()
        cfg["ridge"] = 2.0
        wrong = RecommendationPipeline(
            pipeline.recall,
            pipeline.ranking,
            identity=pipeline.identity,
            online_policy=SlateBandit(cfg),
            candidate_vectors=vectors,
            query_vector=lambda _: [1.0, 0.0],
        )
        with self.assertRaisesRegex(ValueError, "identity mismatch"):
            MarketEnvironment(self.path, self.data, search_pipeline=wrong)
