"""Regression checks for complete assets and the upstream MMR integration."""

from copy import deepcopy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import unittest

import duckdb
import numpy as np

from agent_simulation.platform.mmr import EmbeddingMMR
from agent_simulation.platform.prepare import scope
from agent_simulation.platform.ranking import OfficialRanking
from agent_simulation.platform.recall import DPRRecall


class AssetScopeTests(unittest.TestCase):
    def test_scope_covers_whole_shops_and_initialized_click_history(self):
        connection = duckdb.connect()
        self.addCleanup(connection.close)
        connection.execute(
            "CREATE TABLE seller_history(item_id BIGINT,seller_id BIGINT,time_index BIGINT)"
        )
        connection.execute(
            "INSERT INTO seller_history VALUES (1,10,1),(2,10,2),(3,10,100),(4,20,1)"
        )
        connection.execute(
            "CREATE TABLE products(item_id BIGINT,category_level1_id BIGINT,category_level2_id BIGINT,category_level3_id BIGINT)"
        )
        connection.execute("INSERT INTO products VALUES (1,1,2,3),(2,1,2,3),(3,1,2,3),(4,1,2,3)")
        connection.execute("CREATE TABLE users(user_id BIGINT,gender VARCHAR,age_bucket VARCHAR)")
        connection.execute("INSERT INTO users VALUES (7,'F','24-30')")

        def customer_history(*args):
            return {"short_term_memory": {"search_history": [{"clicked_items": [{"item_id": 4}]}]}}

        catalog = SimpleNamespace(connection=connection, customer_history=customer_history)
        products, users, market, history = scope(catalog, [10], [7], 50)
        self.assertEqual(market, {1, 2})
        self.assertEqual(history, {4})
        self.assertEqual({p["item_id"] for p in products}, {1, 2, 4})
        self.assertEqual(users[0]["user_id"], 7)
        connection.execute("UPDATE products SET category_level1_id=95 WHERE item_id=2")
        with self.assertRaisesRegex(ValueError, "invalid pretrained category_level1_id"):
            scope(catalog, [10], [7], 50)

    def test_preflight_checks_recall_and_history_embeddings(self):
        recall = DPRRecall(None, None, np.ones((1, 2)), [1])
        with self.assertRaisesRegex(ValueError, "missing 1 market"):
            recall.validate_coverage({1, 2}, {7}, set())
        processor = SimpleNamespace(
            item_corpus={1: {}, 2: {}}, item_id2idx={1: 0}, user_features={7: {}}
        )
        ranking = OfficialRanking(None, processor, None, None, {1: 1, 2: 2}, {7: 7})
        with self.assertRaisesRegex(ValueError, "missing 1 products"):
            ranking.validate_coverage({1}, {7}, {2})


class MMRTests(unittest.TestCase):
    def ranking(self):
        return SimpleNamespace(
            item_id_map={10: 10, 20: 20, 30: 30},
            processor=SimpleNamespace(
                item_id2idx={10: 0, 20: 1, 30: 2},
                item_emb=np.array([[1.0, 0.0], [0.99, 0.01], [0.0, 1.0]]),
            ),
            query_embedding=lambda _: np.array([[1.0, 0.0]]),
            item_vectors=lambda ids:np.array([{10:[1.,0.],20:[.99,.01],30:[0.,1.]}[i] for i in ids]),
        )

    def test_upstream_source_is_unmodified(self):
        import agent_simulation.vendor.langchain_mmr as vendor

        root = Path(vendor.__file__).parent
        manifest = json.loads((root / "PROVENANCE.json").read_text())
        for name, entry in manifest["files"].items():
            self.assertEqual(
                hashlib.sha256((root / name).read_bytes()).hexdigest(), entry["sha256"]
            )

    def test_standard_mmr_balances_semantic_relevance_and_redundancy(self):
        context = {"query": "fixture"}
        ranked = [{"item_id": i, "ranking_score": 1.0} for i in [10, 20, 30]]
        saved = deepcopy(ranked)
        self.assertEqual(EmbeddingMMR(self.ranking(), 1.0)(context, ranked, 2), [10, 20])
        self.assertEqual(EmbeddingMMR(self.ranking(), 0.2)(context, ranked, 2), [10, 30])
        self.assertEqual(ranked, saved)
        self.assertEqual(EmbeddingMMR(self.ranking(), 0.5)(context, [], 2), [])
        for value in [-1, 2, float("nan")]:
            with self.assertRaises(ValueError):
                EmbeddingMMR(self.ranking(), value)


if __name__ == "__main__":
    unittest.main()
