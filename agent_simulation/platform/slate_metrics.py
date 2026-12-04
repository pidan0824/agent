"""Comparable observed outcomes over settled slates; no long-horizon value estimate."""

from collections import Counter
from agent_simulation.data.common import require
from agent_simulation.platform.slate_rewards import (
    SCHEMA,
    METRIC_CONTRACT,
    behavior_metrics,
)


def summarize_slates(records):
    """Use union of recalled candidates as coverage denominator, not the whole catalogue."""
    records = list(records)
    require(
        all(r["schema"] == SCHEMA for r in records),
        "Expected current slate reward records",
    )
    require(len({r["semantic_metric"] for r in records}) <= 1, "Mixed semantic metrics")
    require(
        len({r["relevance_model"] for r in records}) <= 1,
        "Mixed relevance score models",
    )
    cycles = {r["market_cycle_id"] for r in records}
    require(len(cycles) <= 1, "Summarize fairness within one market cycle")
    candidates, shown, categories, candidate_categories, sellers = (
        set(),
        set(),
        set(),
        set(),
        set(),
    )
    exposure, targets = Counter(), Counter()
    impressions = clicks = views = purchases = clicked_purchases = converted = (
        applicable
    ) = 0
    competitive_budget = 0.0
    value = 0.0
    unknown_value = 0
    timeline = []
    for record in records:
        candidates.update(record["candidate_item_ids"])
        candidate_categories.update(
            c for c in record["candidate_category_ids"] if c is not None
        )
        shown.update(record["item_ids"])
        categories.update(c for c in record["category_ids"] if c is not None)
        eligible = record["eligible_sellers"]
        sellers.update(eligible)
        budget = sum(record["exposure_weights"])
        for seller in eligible:
            targets[seller] += budget / len(eligible)
        for seller, weight in zip(
            record["seller_ids"], record["exposure_weights"], strict=True
        ):
            exposure[seller] += weight
        impressions += record["displayed_count"]
        clicks += record["clicked_count"]
        views += record["viewed_count"]
        purchases += record["purchased_count"]
        clicked_purchases += record["clicked_purchased_count"]
        converted += record["purchased_count"] > 0
        applicable += record["fairness_applicable"]
        if record["fairness_applicable"]:
            competitive_budget += budget
        if record["purchase_value_raw_proxy"] is None:
            unknown_value += 1
        else:
            value += record["purchase_value_raw_proxy"]
        gap = sum(abs(exposure[s] - targets[s]) for s in sellers)
        timeline.append(
            dict(
                settled_requests=len(timeline) + 1,
                cumulative_clicks=clicks,
                cumulative_purchases=purchases,
                cumulative_purchase_value_raw_proxy=None if unknown_value else value,
                unique_exposed_items=len(shown),
                exposure_target_total_variation=(
                    gap / (2 * competitive_budget) if competitive_budget else None
                ),
            )
        )
    n = len(records)
    return dict(
        settled_requests=n,
        market_cycle_id=next(iter(cycles), None),
        relevance_model=records[0]["relevance_model"] if records else None,
        metric_contract=dict(METRIC_CONTRACT),
        **behavior_metrics(impressions, clicks, views, purchases, clicked_purchases),
        clicked_purchased_count=clicked_purchases,
        purchases_without_explicit_click_count=purchases - clicked_purchases,
        impressions=impressions,
        clicked_count=clicks,
        viewed_count=views,
        purchased_count=purchases,
        purchase_request_rate=converted / n if n else None,
        purchase_value_raw_proxy=None if unknown_value else value,
        unknown_purchase_value_requests=unknown_value,
        mean_semantic_diversity=(
            sum(r["reward_vector"]["diversity"] for r in records) / n if n else None
        ),
        mean_relevance=(
            sum(r["reward_vector"]["relevance"] for r in records) / n if n else None
        ),
        candidate_item_count=len(candidates),
        exposed_item_count=len(shown),
        item_coverage=len(shown) / len(candidates) if candidates else None,
        category_coverage=(
            len(categories) / len(candidate_categories)
            if candidate_categories
            else None
        ),
        seller_coverage=len(exposure) / len(sellers) if sellers else None,
        fairness_applicable_requests=applicable,
        fairness_exposure_budget=competitive_budget,
        discounted_exposure=dict(exposure),
        target_exposure=dict(targets),
        exposure_target_total_variation=(
            timeline[-1]["exposure_target_total_variation"] if timeline else None
        ),
        timeline=timeline,
    )
