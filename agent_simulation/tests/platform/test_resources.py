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
from agent_simulation.platform.prepare import merge_vectors, scope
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

    def test_explicit_market_adds_background_shops_without_future_quotes(self):
        connection = duckdb.connect()
        self.addCleanup(connection.close)
        connection.execute("CREATE TABLE seller_history AS SELECT * FROM "
                           "(VALUES (1,10,1,'observed',10.),(2,20,2,'observed',20.),"
                           "(3,30,100,'observed',30.),(4,40,2,'invalid_price',NULL)) "
                           "v(item_id,seller_id,time_index,price_status,price_raw)")
        connection.execute("CREATE TABLE products AS SELECT item_id,1 AS category_level1_id,"
                           "2 AS category_level2_id,3 AS category_level3_id FROM seller_history")
        connection.execute("CREATE TABLE users AS SELECT 7 AS user_id,'F' AS gender,'24-30' AS age_bucket")
        catalog = SimpleNamespace(connection=connection, customer_history=lambda *a: {
            "short_term_memory": {"search_history": []}})
        _, _, market, _ = scope(catalog, [10], [7], 50, {2, 3, 4})
        self.assertEqual(market, {1, 2})
        _, _, independent, _ = scope(catalog, [], [7], 50, {1, 2, 3, 4})
        self.assertEqual(independent, market)

    def test_incremental_vectors_preserve_product_row_identity(self):
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as tmp:
            old, output = Path(tmp) / "old.npy", Path(tmp) / "merged.npy"
            np.save(old, np.array([[20., 21.], [10., 11.]], dtype=np.float16))
            merge_vectors([1, 2, 3], old, {2: 0, 1: 1},
                          np.array([[30., 31.]], dtype=np.float16), {3: 0}, output)
            np.testing.assert_array_equal(np.load(output), [[10., 11.], [20., 21.], [30., 31.]])
            with self.assertRaisesRegex(ValueError, "Missing encoded product"):
                merge_vectors([4], old, {2: 0, 1: 1}, None, {}, output)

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
