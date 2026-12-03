"""Explicit market membership and bulk cutoff-safe initialization."""

import json
from pathlib import Path

from agent_simulation.data.common import require, rows, sha256
from agent_simulation.data.market.products import PROFILE_FIELDS


def load_market_scope(path, catalog, cutoff):
    scope = json.loads(Path(path).read_text())
    require(scope["schema"] == "market-scope-v1", "Unknown market scope schema")
    require(scope["cutoff_exclusive"] == cutoff, "Market scope cutoff changed")
    require(
        scope["catalog_manifest_sha256"] == sha256(catalog.directory / "manifest.json"),
        "Market scope belongs to another catalog",
    )
    ids = scope["item_ids"]
    require(
        ids and all(type(i) is int and i > 0 for i in ids) and ids == sorted(set(ids)),
        "Invalid market item IDs",
    )
    return ids


def initial_market(catalog, item_ids, cutoff):
    """Latest product facts and latest valid quote are separate historical rows."""
    observations = rows(
        catalog.connection,
        """
        WITH prior AS (
            SELECT * FROM seller_history
            WHERE item_id IN (SELECT unnest(?)) AND time_index<?
        ), latest AS (
            SELECT * FROM prior
            QUALIFY row_number() OVER(PARTITION BY item_id ORDER BY time_index DESC)=1
        ), quotes AS (
            SELECT item_id,price_raw,time_index FROM prior
            WHERE price_status='observed' AND isfinite(price_raw) AND price_raw>0
            QUALIFY row_number() OVER(PARTITION BY item_id ORDER BY time_index DESC)=1
        )
        SELECT latest.*,quotes.price_raw AS quote_price,quotes.time_index AS quote_time
        FROM latest JOIN quotes USING(item_id) ORDER BY item_id
        """,
        [item_ids, cutoff],
    )
    products, prices = {}, {}
    for record in observations:
        key = str(record["item_id"])
        products[key] = {
            **{field: record[field] for field in PROFILE_FIELDS},
            "reference_price_raw": record["price_raw"],
            "reference_price_time_index": record["time_index"],
            "price_status": record["price_status"],
        }
        prices[key] = {
            "price_raw": record["quote_price"],
            "time_index": record["quote_time"],
            "source": "observed_reference",
        }
    return products, prices, sorted(set(item_ids) - set(map(int, products)))
