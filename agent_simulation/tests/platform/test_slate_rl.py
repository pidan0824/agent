"""Integration boundaries for the slate-value experiment, not upstream DQN tests."""

from collections import Counter
from types import SimpleNamespace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock
import numpy as np

from agent_simulation.platform.slate_rl import (
    PreparedSlatePipeline,
    SlateMarketCycle,
    slate_bank,
)
from agent_simulation.platform.pipeline import RecommendationPipeline
from agent_simulation.platform.slate_features import SlateFeatures
from agent_simulation.tests.platform.test_slate import context, ranked, vectors, config


class SlateRLTests(unittest.TestCase):
    def test_bank_is_deterministic_legal_and_deduplicated(self):
        rows = [dict(item_id=i, ranking_score=0.5) for i in range(1, 7)]
        embeddings = np.eye(6)
        first = slate_bank(rows, embeddings, np.ones(6), 3, 6, 17)
        self.assertEqual(first, slate_bank(rows, embeddings, np.ones(6), 3, 6, 17))
        self.assertEqual(first[2], 6)
        self.assertEqual(len(set(map(tuple, first[0]))), 6)
        self.assertTrue(
            all(
                len(x) == len(set(x)) == 3 and set(x) <= set(range(1, 7))
                for x in first[0]
            )
        )

    def test_ranking_runs_once_and_changed_or_reused_request_is_rejected(self):
        ranking = Mock(return_value=[0.9, 0.8, 0.7])
        ranking.history_limit = 20
        ranking.history_categories = lambda history: []
        ranking.item_vectors = lambda ids: vectors(ids)
        ranking.query_embedding = lambda query: np.array([1.0, 0.0])
        p = PreparedSlatePipeline(
            RecommendationPipeline(
                lambda c, n: [{"item_id": i} for i in [1, 2, 3]],
                ranking,
                identity="fixture",
            ),
            weights=config()["profiles"]["conversion"],
            profile="conversion",
        )
        ctx = {**context(), "user_id": 7, "request_id": 1}
        state = p.initial_state()
        p.prepare(ctx, 3, 2)
        p.chosen = [3, 1]
        with self.assertRaisesRegex(ValueError, "changed"):
            p.search({**ctx, "request_id": 2}, 3, 2, policy_state=state)
        ids, trace = p.search(ctx, 3, 2, policy_state=state)
        self.assertEqual(ids, [3, 1])
        self.assertEqual(trace["reranked_item_ids"], [3, 1])
        self.assertEqual(ranking.call_count, 1)
        with self.assertRaisesRegex(ValueError, "Prepare"):
            p.search(ctx, 3, 2, policy_state=state)

    def test_real_multi_item_settlement_and_terminal_boundary_use_same_reward(self):
        s = SlateMarketCycle.__new__(SlateMarketCycle)
        s.done = False
        s.runtime = SimpleNamespace(
            snapshot=lambda: {"clock": {"tick": 0, "termination_reason": "max_ticks"}}
        )

        def finish():
            s.done = True
            return None

        s._next_request = finish
        s.round = 0
        s.horizon = 1
        s.action_count = 1
        s.bank = [[1, 2, 3]]
        s.sources = ["fixture"]
        s.candidate_snapshot = {"query": "fixture"}
        s.unique_actions = 1
        s.rows = []
        s.actor = 7
        s.context = {**context(), "history_categories": []}
        s.features = SlateFeatures(s.context, ranked(), vectors([1, 2, 3]), [1.0, 0.0])
        s.weights = config()["profiles"]["conversion"]
        s.profile = "conversion"
        from agent_simulation.platform.exposure import initial_exposure

        s.ledger = initial_exposure("fixture")
        s.exposure, s.targets = s.ledger["exposure"], s.ledger["target_exposure"]
        s.pipeline = SimpleNamespace(reranker_id="fixture")
        s.run = {"id": 1, "displayed_list": {"request_id": 5}}
        action = {"clicked_item_ids": [1, 3], "purchased_item_ids": [2, 3]}

        async def respond(run):
            run["result"] = {"response": action}

        from agent_simulation.platform.slate_rewards import (
            decision_for_slate,
            settled_reward,
        )

        def settle(runs):
            decision = decision_for_slate(
                s.features,
                s.bank[0],
                s.ledger,
                policy_id=s.pipeline.reranker_id,
                profile=s.profile,
                weights=s.weights,
            )
            runs[0]["settled_result"] = {
                "platform_update": {"slate_reward": settled_reward(decision, action)}
            }

        s.agent = SimpleNamespace(
            open_display=Mock(), choose_response=respond, settle_staged=settle
        )
        with tempfile.TemporaryDirectory() as directory:
            s.directory = Path(directory)
            state, reward, done, row = s.step(0)
        self.assertIsNone(state)
        self.assertTrue(done)
        self.assertEqual(row["record"]["clicked_count"], 2)
        self.assertEqual(row["record"]["viewed_count"], 3)
        self.assertEqual(row["record"]["purchased_count"], 2)
        self.assertAlmostEqual(
            reward,
            sum(s.weights[k] * v for k, v in row["record"]["reward_vector"].items()),
        )
        self.assertEqual(row["end_reason"], "max_ticks")


if __name__ == "__main__":
    unittest.main()
