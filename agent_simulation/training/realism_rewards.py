"""Individual behavior fidelity. Population fidelity is evaluated separately."""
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


def score(case, text):
    """Action fidelity only; contract diagnostics never become prose rewards."""
    action, error, changes, contract_error = decode_completion(case, text)
    if error:
        return dict(reward=-1., individual=0., valid=False, action=None,
                    error=error, normalizations=changes, contract_valid=False,
                    contract_error=contract_error)
    individual = individual_score(case, action)
    return dict(reward=individual, individual=individual, valid=True,
                action=action, error=None, normalizations=changes,
                contract_valid=contract_error is None, contract_error=contract_error)
