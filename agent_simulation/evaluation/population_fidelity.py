"""Empirical distribution fidelity on frozen cohorts; never a per-answer reward.

Each case has equal weight, independently of its number of sampled completions.
Strata use pre-decision attributes. Distances retain their measurement units.
"""
from collections import defaultdict
import math

import numpy as np
from scipy.stats import wasserstein_distance

from agent_simulation.data.common import require


def _items(case):
    return case.get("source_input", {}).get("displayed_items", [])


def strata(case):
    source = case.get("source_input", {})
    if case["stage"] == "response":
        n = len(case["candidate_item_ids"])
        count_bin = "1" if n == 1 else "2-5" if n <= 5 else "6-10" if n <= 10 else "11+"
        categories = {str(x["category_level1_name"]) for x in _items(case) if x.get("category_level1_name")}
        profile = source.get("profile", {})
        result = dict(exposure_count=count_bin,
                      category=next(iter(categories)) if len(categories) == 1 else "mixed" if categories else "unknown",
                      age_bucket=str(profile.get("age_bucket", "unknown")),
                      gender=str(profile.get("gender", "unknown")))
    else:
        products = source.get("owned_products", [])
        requested = {x["item_id"] for x in case["target"]["prices"]}
        categories = {str(x["category_level1_name"]) for x in products
                      if x["item_id"] in requested and x.get("category_level1_name")}
        # The rendered product descriptor may carry category fields absent in raw history.
        if not categories and case.get("direct_request"):
            import json
            view = json.loads(next(m["content"] for m in case["direct_request"]["messages"] if m["role"] == "user"))
            categories = {str(x["product"]["category_level1_name"])
                          for x in view.get("current_state", {}).get("products", [])
                          if x["item_id"] in requested and x.get("product", {}).get("category_level1_name")}
        previous = list(case["previous_prices"].values())
        # Stable order-of-magnitude bins in raw dataset units, not currency assumptions.
        bins = {int(math.floor(math.log10(p))) for p in previous}
        result = dict(category=next(iter(categories)) if len(categories) == 1 else "mixed" if categories else "unknown",
                      previous_price_decade=str(next(iter(bins))) if len(bins) == 1 else "mixed")
    # Optional cohort-defined user groups must be derived from pre-decision metadata.
    result.update(case.get("population_strata", {}))
    return result


def features(case, action):
    if case["stage"] == "response":
        candidates = set(case["candidate_item_ids"])
        require(candidates, "Population metrics need the actual frozen exposure list")
        clicks, buys = set(action["clicked_item_ids"]), set(action["purchased_item_ids"])
        require((clicks | buys) <= candidates, "Action includes an unexposed item")
        views = clicks | buys
        n = len(candidates)
        return {k: [float(v)] for k, v in dict(
            logged_click_count=len(clicks), viewed_count=len(views), purchase_count=len(buys),
            logged_ctr=len(clicks)/n, purchase_implied_ctr=len(views)/n,
            exposure_cvr=len(buys)/n, any_click=bool(views), any_purchase=bool(buys)).items()}
    require(case["stage"] == "seller", "Population metrics support Response and Seller")
    result = defaultdict(list)
    require({x["item_id"] for x in action["prices"]} ==
            {x["item_id"] for x in case["target"]["prices"]}, "Seller item membership changed")
    for row in action["prices"]:
        price, previous = row["price_raw"], case["previous_prices"][str(row["item_id"])]
        require(price > 0 and previous > 0 and math.isfinite(price), "Positive finite prices required")
        log_change = math.log(price / previous)
        delta = price - previous
        direction = 0 if abs(delta) <= 1e-8 else 1 if delta > 0 else -1
        for name, value in dict(up=direction == 1, down=direction == -1, keep=direction == 0,
                                log_price_change=log_change, absolute_log_change=abs(log_change)).items():
            result[name].append(float(value))
    return dict(result)


def _distribution(cases, by_id, normalizers):
    target, predicted = defaultdict(list), defaultdict(list)
    complete = True
    for case in cases:
        observed = features(case, case["target"])
        for key, values in observed.items():
            target[key].extend((value, 1/len(values)) for value in values)
        rows = by_id[case["case_id"]]
        complete &= all(r.get("valid", r.get("action") is not None) and r.get("action") is not None for r in rows)
        for row in rows:
            if row.get("action") is None or not row.get("valid", True):
                continue
            for key, values in features(case, row["action"]).items():
                predicted[key].extend((value, 1/(len(rows)*len(values))) for value in values)
    metrics = {}
    for name, observations in target.items():
        values, weights = zip(*observations)
        output = predicted[name]
        pv, pw = zip(*output) if output else ([], [])
        distance = float(wasserstein_distance(values, pv, u_weights=weights, v_weights=pw)) if complete else None
        scale = normalizers.get(name, 1.)
        metrics[name] = dict(
            observed_mean=float(np.average(values, weights=weights)),
            predicted_mean_valid_only=float(np.average(pv, weights=pw)) if output else None,
            wasserstein=distance, normalized_wasserstein=distance/scale if distance is not None else None,
            normalization_scale=scale,
            normalized_bounded_0_1=name not in ("log_price_change", "absolute_log_change"))
    return dict(cases=len(cases),complete_outputs=bool(complete),metrics=metrics)


def distribution_normalizers(cases):
    if cases[0]["stage"] == "response":
        scale = max(len(c["candidate_item_ids"]) for c in cases)
        return {key: scale for key in ("logged_click_count", "viewed_count", "purchase_count")}
    return {key: math.log(2) for key in ("log_price_change", "absolute_log_change")}


def cohort_report(cases, rows):
    require(cases and len({c["case_id"] for c in cases}) == len(cases), "Unique cohort cases required")
    require(len({c["stage"] for c in cases}) == 1, "Report roles separately")
    by_id = defaultdict(list)
    case_ids = {c["case_id"] for c in cases}
    for row in rows:
        require(row["case_id"] in case_ids, "Unknown prediction case")
        by_id[row["case_id"]].append(row)
    require(set(by_id) == case_ids, "Missing cohort predictions")
    normalizers = distribution_normalizers(cases)
    partitions = defaultdict(list)
    for case in cases:
        for key, value in strata(case).items():
            partitions[key, str(value)].append(case)
    grouped = {}
    for (key, value), members in sorted(partitions.items()):
        grouped.setdefault(key, {})[value] = _distribution(members, by_id, normalizers)
    return dict(
        samples=len(rows),cases=len(cases),
        valid_rate=float(np.mean([r.get("valid", r.get("action") is not None) for r in rows])),
        contract_valid_rate=float(np.mean([r.get("contract_valid", r.get("valid", True)) for r in rows])),
        individual_mean=float(np.mean([np.mean([r["individual"] for r in by_id[c["case_id"]]]) for c in cases])),
        population=dict(protocol="grouped-wasserstein-v1",
            scope="Fixed cohort, equal case weight; shortlist-conditional for Customer. Not natural platform prevalence.",
            denominators="CTR and exposure CVR use frozen candidate counts; purchased items imply views only in explicitly named metrics.",
            invalid_policy="Invalid actions remain counted; distance is unavailable for affected groups, not scored as no action.",
            price_scale="Log-price distances divided by log(2); unbounded, with no tail clipping.",
            holding_duration="Unavailable: sparse quote observations do not establish continuous unchanged-price duration.",
            overall=_distribution(cases, by_id, normalizers), groups=grouped))
