"""Settled slate rewards and a recoverable export of the transactional audit log."""

import argparse
from contextlib import closing
from copy import deepcopy
import json
from pathlib import Path
import sqlite3
from tempfile import NamedTemporaryFile

from agent_simulation.data.common import require

OBJECTIVES = ("click", "purchase", "diversity", "fairness", "relevance", "value")
SCHEMA = "slate-reward-v2"


def settled_reward(decision, action):
    """Observed short-term outcomes plus semantic/stateful slate metrics."""
    selected = decision["selected"]
    ids = [row["item_id"] for row in selected]
    clicks, purchases = set(action["clicked_item_ids"]), set(action["purchased_item_ids"])
    views, count = clicks | purchases, len(ids)
    purchased_prices = [r["price_raw"] for r in selected if r["item_id"] in purchases]
    purchase_value = sum(purchased_prices) if all(p is not None for p in purchased_prices) else None
    scale, budget = decision["value_scale_raw"], decision["exposure_budget"]
    vector = dict(
        click=len(views) / count if count else 0.0,
        purchase=len(purchases) / count if count else 0.0,
        diversity=decision["diversity"],
        fairness=(
            (decision["fairness_gap_before"] - decision["fairness_gap_after"]) / budget
            if decision["fairness_applicable"]
            else 0.0
        ),
        relevance=sum(r["semantic_relevance"] for r in selected) / count if count else 0.0,
        value=(purchase_value / scale if scale else 0.0) if purchase_value is not None else None,
    )
    weights = deepcopy(decision["weights"])
    return dict(
        schema=SCHEMA,
        policy_id=decision["policy_id"],
        profile=decision["profile"],
        weights=weights,
        item_ids=ids,
        seller_ids=[r["seller_id"] for r in selected],
        eligible_sellers=deepcopy(decision["eligible_sellers"]),
        candidate_item_ids=deepcopy(decision["candidate_item_ids"]),
        candidate_category_ids=deepcopy(decision["candidate_category_ids"]),
        category_ids=[r["category_id"] for r in selected],
        exposure_weights=[r["exposure_weight"] for r in selected],
        displayed_count=count,
        clicked_item_ids=[i for i in ids if i in clicks],
        purchased_item_ids=[i for i in ids if i in purchases],
        clicked_count=len(clicks),
        viewed_count=len(views),
        purchased_count=len(purchases),
        fairness_applicable=decision["fairness_applicable"],
        semantic_metric=decision["semantic_metric"],
        purchase_value_raw_proxy=purchase_value,
        value_scale_raw=scale,
        reward_vector=vector,
        weighted_reward=sum(weights[k] * vector[k] for k in OBJECTIVES if weights[k]),
    )


def export_slate_rewards(db, path):
    """Export committed online-policy responses only; SQLite remains authoritative.

    A failed batch contributes no successful calls. Failed exports leave the
    previous file untouched and can be retried without model inference.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    count = 0
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, prefix="." + path.name + ".", delete=False
        ) as stream:
            temporary = Path(stream.name)
            for call_id, raw in db.execute(
                "SELECT id,result FROM calls WHERE role='customer' "
                "AND name='submit_response' AND error IS NULL ORDER BY id"
            ):
                result = json.loads(raw)
                update = result.get("platform_update")
                if update is None:
                    continue
                record = update.get("slate_reward")
                require(
                    isinstance(record, dict) and record.get("schema") == SCHEMA,
                    f"Settled call {call_id} has no {SCHEMA} record; regenerate with current code",
                )
                stream.write(
                    json.dumps({"call_id": call_id, **record}, ensure_ascii=False, allow_nan=False)
                    + "\n"
                )
                count += 1
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    require(
        args.store.resolve() != args.output.resolve(), "Export must not overwrite the runtime store"
    )
    with closing(sqlite3.connect(args.store.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        count = export_slate_rewards(db, args.output)
    print(json.dumps({"slate_reward_records": count, "output": str(args.output)}))


if __name__ == "__main__":
    main()
