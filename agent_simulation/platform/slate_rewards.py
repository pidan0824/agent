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
SCHEMA = "slate-reward-v3"
METRIC_CONTRACT = {
    "unit": "distinct product per displayed request",
    "ctr": "explicit clicked products / displayed products",
    "view_rate": "(clicked union purchased) products / displayed products",
    "exposure_purchase_rate": "purchased products / displayed products",
    "post_click_cvr": "(clicked intersection purchased) products / clicked products",
    "post_view_cvr": "purchased products / (clicked union purchased) products",
    "purchase_request_rate": "requests with purchase / settled requests",
    "purchase_value_raw_proxy": "sum of displayed price_raw for purchased products; one unit per product",
    "currency": "source price_raw scale; not verified CNY",
    "zero_denominator": "null (undefined), not zero",
    "reward_click": "view_rate",
    "reward_purchase": "exposure_purchase_rate",
    "reward_value": "purchase_value_raw_proxy / sum of top-K candidate price_raw",
}


def behavior_metrics(impressions, clicks, views, purchases, clicked_purchases):
    """Ratios of summed event counts; purchases without explicit clicks remain visible."""
    return dict(
        ctr=clicks / impressions if impressions else None,
        view_rate=views / impressions if impressions else None,
        exposure_purchase_rate=purchases / impressions if impressions else None,
        post_click_cvr=clicked_purchases / clicks if clicks else None,
        post_view_cvr=purchases / views if views else None,
    )


def decision_for_slate(features, ids, state, *, policy_id, profile, weights):
    """Commit one selected list to the caller-owned market ledger."""
    from agent_simulation.platform.exposure import begin_exposure, add_exposure, gap
    from agent_simulation.platform.slate_features import attention, SEMANTIC_METRIC

    positions = [features.ids.index(i) for i in ids]
    eligible = sorted(set(features.sellers))
    budget, before = begin_exposure(state, eligible, len(ids))
    selected = []
    for position, i in enumerate(positions):
        weight = attention(position)
        add_exposure(state, features.sellers[i], weight)
        selected.append(
            dict(
                item_id=features.ids[i],
                seller_id=int(features.sellers[i]),
                price_raw=features.prices[i],
                category_id=features.products[i].get("category_level3_id"),
                relevance_score=float(features.relevance[i]),
                exposure_weight=weight,
            )
        )
    return dict(
        policy_id=policy_id,
        profile=profile,
        weights=dict(weights),
        selected=selected,
        market_cycle_id=state["market_cycle_id"],
        eligible_sellers=list(map(int, eligible)),
        candidate_item_ids=features.ids,
        candidate_category_ids=[p.get("category_level3_id") for p in features.products],
        diversity=features.diversity(positions),
        fairness_applicable=len(eligible) > 1,
        fairness_gap_before=before,
        fairness_gap_after=gap(state, eligible),
        exposure_budget=budget,
        value_scale_raw=sum(
            sorted([p for p in features.prices if p is not None], reverse=True)[
                : len(ids)
            ]
        ),
        semantic_metric=SEMANTIC_METRIC,
        relevance_model=features.relevance_model,
    )


def settled_reward(decision, action):
    """Observed short-term outcomes plus semantic/stateful slate metrics."""
    selected = decision["selected"]
    ids = [row["item_id"] for row in selected]
    clicks, purchases = set(action["clicked_item_ids"]), set(
        action["purchased_item_ids"]
    )
    views, count = clicks | purchases, len(ids)
    purchased_prices = [r["price_raw"] for r in selected if r["item_id"] in purchases]
    purchase_value = (
        sum(purchased_prices) if all(p is not None for p in purchased_prices) else None
    )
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
        relevance=(
            sum(r["relevance_score"] for r in selected) / count if count else 0.0
        ),
        value=(
            (purchase_value / scale if scale else 0.0)
            if purchase_value is not None
            else None
        ),
    )
    weights = deepcopy(decision["weights"])
    return dict(
        schema=SCHEMA,
        market_cycle_id=decision["market_cycle_id"],
        metric_contract=deepcopy(METRIC_CONTRACT),
        behavior_metrics=behavior_metrics(
            count, len(clicks), len(views), len(purchases), len(clicks & purchases)
        ),
        clicked_purchased_count=len(clicks & purchases),
        purchases_without_explicit_click_count=len(purchases - clicks),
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
        relevance_model=decision.get("relevance_model", "bge-cosine-proxy"),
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
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix="." + path.name + ".",
            delete=False,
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
                    json.dumps(
                        {"call_id": call_id, **record},
                        ensure_ascii=False,
                        allow_nan=False,
                    )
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
        args.store.resolve() != args.output.resolve(),
        "Export must not overwrite the runtime store",
    )
    with closing(
        sqlite3.connect(args.store.resolve().as_uri() + "?mode=ro", uri=True)
    ) as db:
        count = export_slate_rewards(db, args.output)
    print(json.dumps({"slate_reward_records": count, "output": str(args.output)}))


if __name__ == "__main__":
    main()
