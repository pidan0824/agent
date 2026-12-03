"""Independent market membership, historical prices and active Seller scheduling."""

from contextlib import closing
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from agent_simulation.data.catalog import DataRepository
from agent_simulation.data.common import sha256
from agent_simulation.data.history_records import last_valid_reference
from agent_simulation.data.market_scope import initial_market, load_market_scope
from agent_simulation.environment.market import MarketEnvironment
from agent_simulation.tests.data.fixtures import CatalogFixture


class MarketScopeTests(CatalogFixture, unittest.TestCase):
    def test_bulk_initialization_matches_historical_facts_and_quotes(self):
        data = DataRepository(self.catalog.connection, self.cfg, 4)
        products, prices, excluded = initial_market(self.catalog, [1, 2, 3, 999], 4)
        self.assertEqual(excluded, [999])
        for item in (1, 2, 3):
            self.assertEqual(products[str(item)], data.product(item))
            quote = last_valid_reference(data.records(item), 4)
            self.assertEqual(prices[str(item)]["price_raw"], quote["price_raw"])
            self.assertEqual(prices[str(item)]["time_index"], quote["time_index"])

    def test_background_products_remain_searchable_without_seller_memory(self):
        data = DataRepository(self.catalog.connection, self.cfg, 4)
        with tempfile.TemporaryDirectory() as tmp:
            # No background histories are scanned merely to initialize a market.
            with patch.object(
                data, "records", side_effect=AssertionError("background history scan")
            ):
                runtime = MarketEnvironment.create(
                    Path(tmp) / "market.sqlite",
                    data,
                    [1, 2, 3],
                    {1: []},
                    catalog=self.catalog,
                    active_sellers=[],
                )
            with closing(runtime):
                state = runtime.snapshot()
                self.assertEqual(state["active_sellers"], [])
                self.assertEqual(state["initial_seller_memory"], {})
                self.assertEqual(set(state["products"]), {"1", "2", "3"})
                result = runtime.execute("customer", 1, "search_products", {"query": "公开竞品"})
                self.assertTrue(result["displayed_items"])

    def test_market_manifest_rejects_changed_cutoff_or_catalog(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "market.json"
            scope = dict(
                schema="market-scope-v1",
                cutoff_exclusive=4,
                item_ids=[1, 2, 3],
                catalog_manifest_sha256=sha256(self.catalog.directory / "manifest.json"),
            )
            path.write_text(json.dumps(scope))
            self.assertEqual(load_market_scope(path, self.catalog, 4), [1, 2, 3])
            with self.assertRaisesRegex(ValueError, "cutoff"):
                load_market_scope(path, self.catalog, 5)
            scope["catalog_manifest_sha256"] = "changed"
            path.write_text(json.dumps(scope))
            with self.assertRaisesRegex(ValueError, "another catalog"):
                load_market_scope(path, self.catalog, 4)
