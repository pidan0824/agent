"""Reward arithmetic and recoverable export, independent of model predictions."""

from copy import deepcopy
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

from agent_simulation.platform.slate_rewards import settled_reward, export_slate_rewards


class RewardTests(unittest.TestCase):
    def test_multi_item_outcomes_use_observations_and_exclude_exploration(self):
        decision = dict(
            policy_id="test",
            market_cycle_id="fixture",
            profile="conversion",
            eligible_sellers=[10, 20],
            candidate_item_ids=[1, 2, 3],
            candidate_category_ids=[1, 1, 2],
            diversity=0.5,
            fairness_applicable=True,
            fairness_gap_before=1.0,
            fairness_gap_after=0.5,
            exposure_budget=1.0,
            value_scale_raw=60.0,
            semantic_metric="fixture",
            weights=dict(
                click=0.2,
                purchase=0.6,
                diversity=0.1,
                fairness=0.1,
                relevance=0.0,
                value=0.0,
            ),
            selected=[
                dict(
                    item_id=i,
                    seller_id=10 if i < 3 else 20,
                    price_raw=i * 10.0,
                    relevance_score=0.8,
                    category_id=1,
                    exposure_weight=1 / 3,
                    marginal_rewards=dict(
                        click=0.99, purchase=0.99, diversity=d, fairness=f
                    ),
                    exploration_bonus=100,
                    score=1000,
                )
                for i, d, f in [(1, 1.0, 0.9), (2, 0.0, 0.1), (3, 0.5, 0.5)]
            ],
        )
        original = deepcopy(decision)
        reward = settled_reward(
            decision, dict(clicked_item_ids=[3, 1], purchased_item_ids=[2, 1])
        )
        for key, value in dict(
            click=1.0,
            purchase=2 / 3,
            diversity=0.5,
            fairness=0.5,
            relevance=0.8,
            value=0.5,
        ).items():
            self.assertAlmostEqual(reward["reward_vector"][key], value)
        self.assertAlmostEqual(reward["weighted_reward"], 0.7)
        self.assertEqual(
            (
                reward["clicked_count"],
                reward["viewed_count"],
                reward["purchased_count"],
            ),
            (2, 3, 2),
        )
        self.assertEqual(reward["clicked_item_ids"], [1, 3])
        self.assertEqual(reward["purchased_item_ids"], [1, 2])
        self.assertEqual(decision, original)

    def test_business_denominators_keep_implicit_views_separate(self):
        from agent_simulation.platform.slate_rewards import behavior_metrics

        metrics = behavior_metrics(5, 2, 3, 2, 1)
        self.assertEqual(metrics["ctr"], 0.4)
        self.assertEqual(metrics["exposure_purchase_rate"], 0.4)
        self.assertEqual(metrics["post_click_cvr"], 0.5)
        self.assertAlmostEqual(metrics["post_view_cvr"], 2 / 3)
        self.assertIsNone(behavior_metrics(5, 0, 0, 0, 0)["post_click_cvr"])

    def test_export_failure_preserves_file_and_retry_exports_once(self):
        with tempfile.TemporaryDirectory() as directory, sqlite3.connect(
            ":memory:"
        ) as db:
            db.execute(
                "CREATE TABLE calls(id INTEGER,role TEXT,name TEXT,result TEXT,error TEXT)"
            )
            record = dict(schema="slate-reward-v3", request_id=7)
            db.execute(
                "INSERT INTO calls VALUES(1,'customer','submit_response',?,NULL)",
                [json.dumps({"platform_update": {"slate_reward": record}})],
            )
            db.execute(
                "INSERT INTO calls VALUES(2,'customer','submit_response',?,NULL)",
                [json.dumps({"platform_update": {}})],
            )
            # Failed attempts and non-bandit settlements carry no score.
            db.execute(
                "INSERT INTO calls VALUES(3,'customer','submit_response',NULL,'failed')"
            )
            db.execute(
                "INSERT INTO calls VALUES(4,'customer','submit_response','{}',NULL)"
            )
            output = Path(directory) / "slate_rewards.jsonl"
            output.write_text("previous complete export\n")
            with self.assertRaisesRegex(ValueError, "Settled call 2"):
                export_slate_rewards(db, output)
            self.assertEqual(output.read_text(), "previous complete export\n")
            self.assertEqual(list(Path(directory).iterdir()), [output])
            db.execute("DELETE FROM calls WHERE id=2")
            self.assertEqual(export_slate_rewards(db, output), 1)
            self.assertEqual(json.loads(output.read_text()), dict(call_id=1, **record))
            self.assertEqual(export_slate_rewards(db, output), 1)
            self.assertEqual(len(output.read_text().splitlines()), 1)


if __name__ == "__main__":
    unittest.main()
