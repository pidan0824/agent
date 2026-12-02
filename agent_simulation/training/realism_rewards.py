"""Observable behavior rewards and a frozen-cohort calibration surrogate.

No prose judge: CoT is an output contract, not ground-truth intent.
"""
from collections import defaultdict
import math
import numpy as np
from agent_simulation.agents.actions import normalize_response_sets
from agent_simulation.agents.schemas import strict_json, validate_arguments
from agent_simulation.data.common import require


def response_score(prediction, target):
    # An extra click on a correctly purchased item is compatible with the log.
    clicks = set(prediction["clicked_item_ids"])
    purchases = set(prediction["purchased_item_ids"])
    clicks -= purchases & set(target["purchased_item_ids"]) - set(target["clicked_item_ids"])
    predicted = {("click", x) for x in clicks} | {("purchase", x) for x in purchases}
    observed = {("click", x) for x in target["clicked_item_ids"]} | {
        ("purchase", x) for x in target["purchased_item_ids"]}
    return 2 * len(predicted & observed) / (len(predicted) + len(observed)) if predicted or observed else 1.0


def direction(price, previous):
    delta = price - previous
    return 0 if abs(delta) <= 1e-8 else (1 if delta > 0 else -1)


def individual_score(case, action, *, price_log_scale=0.1):
    if case["stage"] == "response":
        return response_score(action, case["target"])
    require(price_log_scale > 0, "Positive price error scale required")
    target = {x["item_id"]: x["price_raw"] for x in case["target"]["prices"]}
    scores = []
    for row in action["prices"]:
        item, price = row["item_id"], row["price_raw"]
        previous = case["previous_prices"][str(item)]
        observed = target[item]
        magnitude = math.exp(-abs(math.log(price / observed)) / price_log_scale)
        same_direction = direction(price, previous) == direction(observed, previous)
        scores.append(.75 * magnitude + .25 * same_direction)
    return float(np.mean(scores))


def behavior_features(case, action):
    """Bounded moments. Validity is explicit; invalid is not a no-action example."""
    if action is None:
        return np.zeros(5 if case["stage"] == "response" else 4)
    if case["stage"] == "response":
        clicked = set(action["clicked_item_ids"])
        bought = set(action["purchased_item_ids"])
        viewed = clicked | bought  # purchase-implied viewing; strict clicks remain in actions
        return np.array([1., bool(viewed), bool(bought), len(viewed) > 1, min(len(viewed), 4) / 4])
    values = []
    for row in action["prices"]:
        previous = case["previous_prices"][str(row["item_id"])]
        change = direction(row["price_raw"], previous)
        values.append([1., change > 0, change < 0,
                       min(abs(math.log(row["price_raw"] / previous)) / math.log(2), 1.)])
    return np.mean(values, axis=0)


def decode_completion(case, text):
    """Use the existing output schema; preserve errors and any lossless recovery."""
    try:
        value, changes = normalize_response_sets(strict_json(text))
        schema = case["student_request"]["final_schema"]
        validate_arguments(value, {"type":"object","required":["action"],
                                   "properties":{"action":schema["properties"]["action"]}})
        action = value["action"]
        if case["stage"] == "seller":
            require(all(type(x["price_raw"]) in (int, float) and math.isfinite(x["price_raw"])
                        and x["price_raw"] > 0 for x in action["prices"]), "RL pilot needs positive prices")
        contract_error = None
        try:
            validate_arguments(value, schema)
        except (ValueError, TypeError) as error:
            contract_error = str(error)
        return action, None, changes, contract_error
    except (ValueError, TypeError) as error:
        return None, str(error), [], str(error)


class CohortCalibration:
    """One-candidate replacement gain around a frozen starting-policy cohort.

    Each candidate gets its own marginal gain. A shared batch bonus would cancel
    under GRPO centering. This is a local surrogate, not an unbiased estimator of
    whole-platform distribution loss.
    """
    def __init__(self, cases, baseline):
        require(cases and len(cases) == len({c["case_id"] for c in cases}), "Unique cohort cases required")
        self.anchors = {c["case_id"]: np.mean([
            behavior_features(c, action) for action in baseline[c["case_id"]]], axis=0) for c in cases}
        self.target = np.mean([behavior_features(c, c["target"]) for c in cases], axis=0)
        self.mean = np.mean(list(self.anchors.values()), axis=0)
        self.n = len(cases)
        self.distance = float(np.mean((self.mean - self.target) ** 2))

    def gain(self, case, action):
        revised = self.mean + (behavior_features(case, action) - self.anchors[case["case_id"]]) / self.n
        return float(np.clip(self.n * (self.distance - np.mean((revised - self.target) ** 2)), -1, 1))

    def report(self):
        return dict(target=self.target.tolist(), baseline=self.mean.tolist(), mse=self.distance,
                    cases=self.n, scope="Equal-weight selected training cohort; not natural population prevalence")


def intent_scores(cases):
    """Frozen query/title cosine proxy; no inference of hidden stable preferences."""
    from agent_simulation.agents.prompts.customer import decode_input
    from agent_simulation.agents.retrieval.bge_encoder import bge_encoder
    from agent_simulation import PROJECT_ROOT
    rows = {}
    for case in cases:
        if case["stage"] != "response":
            continue
        content = next(m["content"] for m in case["student_request"]["messages"] if m["role"] == "user")
        view = decode_input(content)
        rows[case["case_id"]] = (view["query"], {x["item_id"]: x["item_title"] for x in view["displayed_items"]})
    if not rows:
        return {}
    encoder, _ = bge_encoder(str(PROJECT_ROOT / "models/bge-small-zh-v1.5"), device="cpu")
    texts = list(dict.fromkeys(t for query, items in rows.values() for t in [query, *items.values()]))
    vectors = dict(zip(texts, encoder.encode_many(texts)))
    return {key: {item: float(np.clip(vectors[query] @ vectors[title], 0, 1))
                  for item, title in items.items()} for key, (query, items) in rows.items()}


def score(case, text, *, calibration=None, intent=None, population_weight=.1, intent_weight=.1, format_penalty=.05):
    require(0 <= population_weight <= 1 and 0 <= intent_weight <= 1, "Reward weights must be in [0,1]")
    action, error, changes, contract_error = decode_completion(case, text)
    if error:
        return dict(reward=-1., individual=0., intent=None, population_gain=0., valid=False,
                    action=None, error=error, normalizations=changes,
                    contract_valid=False, contract_error=contract_error)
    individual = individual_score(case, action)
    semantic = .5
    if case["stage"] == "response" and intent is not None:
        chosen = set(action["clicked_item_ids"]) | set(action["purchased_item_ids"])
        semantic = float(np.mean([intent[x] for x in chosen])) if chosen else .5
    gain = calibration.gain(case, action) if calibration else 0.
    weight = population_weight if calibration else 0.
    semantic_weight = intent_weight if case["stage"] == "response" and intent is not None else 0.
    require(weight + semantic_weight <= 1 and 0 <= format_penalty <= 1, "Invalid reward mixture")
    reward = ((1 - weight - semantic_weight) * individual + semantic_weight * semantic
              + weight * gain - format_penalty * bool(contract_error))
    return dict(reward=reward, individual=individual, intent=semantic, population_gain=gain,
                valid=True, action=action, error=None, normalizations=changes,
                contract_valid=contract_error is None, contract_error=contract_error)


def cohort_report(cases, rows):
    by_id = defaultdict(list)
    for row in rows:
        by_id[row["case_id"]].append(row)
    expected = np.mean([behavior_features(c, c["target"]) for c in cases], axis=0)
    actual = np.mean([np.mean([behavior_features(c, r["action"]) for r in by_id[c["case_id"]]], axis=0)
                      for c in cases], axis=0)
    names = (["valid", "purchase_implied_view", "purchase", "multi_item", "capped_item_count_div4"]
             if cases[0]["stage"] == "response" else ["valid", "up", "down", "capped_log_price_change"])
    return dict(samples=len(rows), cases=len(cases), valid_rate=float(np.mean([r["valid"] for r in rows])),
                contract_valid_rate=float(np.mean([r["contract_valid"] for r in rows])),
                individual_mean=float(np.mean([r["individual"] for r in rows])),
                population_mse=float(np.mean((actual - expected) ** 2)),
                observed=dict(zip(names, expected.tolist())), predicted=dict(zip(names, actual.tolist())))
