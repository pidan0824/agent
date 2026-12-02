"""Configurable interleaving of upstream recall rankings within one exposure pool."""
import json
import math
from pathlib import Path
import random

from agent_simulation.data.common import require

DEFAULT_RECALL_POLICY = Path(__file__).resolve().parents[2] / "configs/customer_shortlists.json"
ROUTES = {"content", "random", "collaborative"}


def validate_recall_policy(policy):
    require(isinstance(policy, dict) and set(policy) == {"route_weights"}, "Expected route_weights recall policy")
    weights = policy["route_weights"]
    require(isinstance(weights, dict) and set(weights) == ROUTES, "Specify all three recall route weights")
    require(all(type(v) in (int, float) and math.isfinite(v) and v >= 0 for v in weights.values()),
            "Recall weights must be finite nonnegative numbers")
    scale = max(weights.values())
    require(scale > 0, "At least one recall route must be enabled")
    total = sum(v / scale for v in weights.values())
    return {"route_weights": {k: (weights[k] / scale) / total for k in sorted(weights)}}


def load_recall_policy(path=None):
    return validate_recall_policy(json.loads(Path(path or DEFAULT_RECALL_POLICY).read_text()))


def merge_recall(rankings, weights, *, count, seed):
    """Smooth weighted round-robin; credit and attribution count unique selected IDs.

    Each route retains upstream order. Duplicates consume no slots. Exhausted
    routes release their share to the remaining routes. No category admission gate.
    """
    require(type(count) is int and count >= 0, "Invalid recall count")
    require(set(rankings) <= ROUTES and all(k in weights for k in rankings), "Unknown recall ranking")
    require(all(type(v) in (int, float) and math.isfinite(v) and v >= 0 for v in weights.values()),
            "Invalid recall weights")
    active = {k: iter(v) for k, v in sorted(rankings.items()) if weights[k] > 0}
    heads, credit, selected, attribution = {}, dict.fromkeys(active, 0.), set(), []
    rng = random.Random(seed)
    while active and len(attribution) < count:
        for k in list(active):
            while k not in heads or heads[k] in selected:
                try: heads[k] = next(active[k])
                except StopIteration:
                    del active[k];heads.pop(k, None);break
        if not active: break
        total = sum(weights[k] for k in active)
        for k in active: credit[k] += weights[k] / total
        route = max(active, key=lambda k: (credit[k], rng.random()))
        item = heads.pop(route);selected.add(item);credit[route] -= 1
        attribution.append({"item_id": item, "route": route})
    return [row["item_id"] for row in attribution], attribution
