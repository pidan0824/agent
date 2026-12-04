"""Experimental multi-objective greedy slate policy with redundancy and UCB bonuses.

MMR: Carbonell & Goldstein, SIGIR 1998.
Ridge/UCB: Li et al., WWW 2010. This shared-feature, multi-reward slate
composition is an engineering adaptation, not either paper's full algorithm.
"""

from copy import deepcopy
import json
import math
from pathlib import Path
import numpy as np

from agent_simulation.data.common import require, canonical_digest
from agent_simulation.platform.reward_model import LinearRewards
from agent_simulation.platform.exposure import (
    initial_exposure,
    begin_exposure,
    exposure_gain,
    add_exposure,
    gap as exposure_gap,
)
from agent_simulation.platform.slate_rewards import (
    OBJECTIVES,
    settled_reward,
    decision_for_slate,
)
from agent_simulation.platform.slate_features import (
    FEATURES,
    SlateFeatures,
    attention,
    SEMANTIC_METRIC,
)

PROTOCOL = "contextual-slate-v3"


class SlateBandit:
    def __init__(self, config):
        required = {
            "protocol",
            "ridge",
            "exploration",
            "purchase_prior_scale",
            "profiles",
            "default_profile",
        }
        require(
            set(config) == required and config["protocol"] == PROTOCOL,
            "Invalid slate configuration",
        )
        require(
            type(config["exploration"]) in (int, float)
            and math.isfinite(config["exploration"])
            and config["exploration"] >= 0,
            "Invalid exploration coefficient",
        )
        require(
            type(config["purchase_prior_scale"]) in (int, float)
            and 0 <= config["purchase_prior_scale"] <= 1,
            "Invalid purchase prior scale",
        )
        require(
            config["profiles"] and config["default_profile"] in config["profiles"],
            "Missing reward profile",
        )
        for profile in config["profiles"].values():
            require(
                bool(profile)
                and set(profile) <= set(OBJECTIVES)
                and all(
                    type(w) in (int, float) and math.isfinite(w) and w >= 0
                    for w in profile.values()
                )
                and math.isclose(sum(profile.values()), 1.0),
                "Reward weights must be nonnegative and sum to one",
            )
        self.config = deepcopy(config)
        self.config["profiles"] = {
            name: {key: weights.get(key, 0.0) for key in OBJECTIVES}
            for name, weights in config["profiles"].items()
        }
        self.identity = PROTOCOL + ":" + canonical_digest(self.config)
        prior = np.zeros((len(FEATURES), 2))
        prior[FEATURES.index("ranking_score")] = [1.0, config["purchase_prior_scale"]]
        self.predictor = LinearRewards(prior, config["ridge"])

    @classmethod
    def load(cls, path):
        return cls(json.loads(Path(path).read_text()))

    def initial_state(self, cycle_id="market"):
        return dict(
            protocol=PROTOCOL,
            identity=self.identity,
            profile=self.config["default_profile"],
            predictor=self.predictor.initial_state(),
            **initial_exposure(cycle_id),
            displayed_requests=0,
            settled_requests=0,
        )

    def validate_state(self, state):
        require(
            state["protocol"] == PROTOCOL and state["identity"] == self.identity,
            "Persisted slate policy differs from configured policy",
        )
        require(state["profile"] in self.config["profiles"], "Unknown reward profile")

    def set_profile(self, state, name):
        self.validate_state(state)
        require(name in self.config["profiles"], "Unknown reward profile")
        return {**state, "profile": name}

    def select(self, context, ranked, top_k, state, *, embeddings, query_embedding):
        self.validate_state(state)
        updated = deepcopy(state)
        weights = self.config["profiles"][state["profile"]]
        features = SlateFeatures(context, ranked, embeddings, query_embedding)
        count = min(top_k, len(ranked))
        eligible = sorted(set(features.sellers))
        budget, gap_before = begin_exposure(updated, eligible, count)
        fairness_applicable = len(eligible) > 1
        known_prices = [p for p in features.prices if p is not None]
        require(
            not weights["value"] or len(known_prices) == len(features.prices),
            "Value optimization requires known candidate prices",
        )
        value_scale = sum(sorted(known_prices, reverse=True)[:count])
        selected, decisions = [], []
        while len(selected) < count:
            remaining = [i for i in range(len(ranked)) if i not in selected]
            x = features.at_position(remaining, selected)
            means, radius = self.predictor.predict(state["predictor"], x)
            position_weight = attention(len(selected))
            diversity_before = features.diversity(selected)
            alternatives = []
            for j, i in enumerate(remaining):
                seller = features.sellers[i]
                fairness_gain = (
                    exposure_gain(updated, seller, position_weight, budget)
                    if fairness_applicable
                    else 0.0
                )
                price_share = (
                    features.prices[i] / value_scale
                    if features.prices[i] is not None and value_scale
                    else 0.0
                )
                vector = dict(
                    click=float(means[j, 0]) / count,
                    purchase=float(means[j, 1]) / count,
                    diversity=features.diversity([*selected, i]) - diversity_before,
                    fairness=fairness_gain,
                    relevance=float(features.relevance[i]) / count,
                    value=float(means[j, 1]) * price_share,
                )
                bonus = (
                    self.config["exploration"]
                    * (
                        (weights["click"] + weights["purchase"]) / count
                        + weights["value"] * price_share
                    )
                    * float(radius[j])
                )
                total = sum(weights[k] * vector[k] for k in OBJECTIVES) + bonus
                alternatives.append((total, i, j, vector, bonus))
            total, i, j, vector, bonus = max(
                alternatives, key=lambda a: (a[0], -features.ids[a[1]])
            )
            seller = features.sellers[i]
            add_exposure(updated, seller, position_weight)
            decisions.append(
                dict(
                    item_id=features.ids[i],
                    seller_id=int(seller),
                    position=len(selected),
                    exposure_weight=position_weight,
                    features=x[j].tolist(),
                    marginal_rewards=vector,
                    exploration_bonus=bonus,
                    score=total,
                    relevance_score=float(features.relevance[i]),
                    price_raw=features.prices[i],
                    category_id=features.products[i].get("category_level3_id"),
                )
            )
            selected.append(i)
        gap_after = exposure_gap(updated, eligible)
        updated["displayed_requests"] += 1
        expected = {
            k: sum(r["marginal_rewards"][k] for r in decisions) for k in OBJECTIVES
        }
        trace = dict(
            protocol=PROTOCOL,
            market_cycle_id=updated["market_cycle_id"],
            policy_id=self.identity,
            profile=state["profile"],
            weights=deepcopy(weights),
            feature_names=list(FEATURES),
            selected=decisions,
            eligible_sellers=list(map(int, eligible)),
            candidate_item_ids=features.ids,
            candidate_category_ids=[
                p.get("category_level3_id") for p in features.products
            ],
            observations_before=state["predictor"]["observations"],
            selection="experimental_greedy_multiobjective_ucb",
            propensity=1.0,
            semantic_metric=SEMANTIC_METRIC,
            relevance_model=features.relevance_model,
            pair_distances=features.distance[np.ix_(selected, selected)].tolist(),
            expected_reward_vector=expected,
            diversity=features.diversity(selected),
            fairness_applicable=fairness_applicable,
            fairness_gap_before=gap_before,
            fairness_gap_after=gap_after,
            exposure_budget=budget,
            value_scale_raw=value_scale,
        )
        return [features.ids[i] for i in selected], trace, updated

    @staticmethod
    def portfolio_features(features, ids):
        """Same position features as greedy selection, frozen for one complete slate."""
        selected, rows = [], []
        for item in ids:
            index = features.ids.index(item)
            rows.append(features.at_position([index], selected)[0])
            selected.append(index)
        return np.asarray(rows)

    def choose_portfolio(self, predictor_state, features, bank, ledger, weights):
        """Score the exact same complete-slate action bank supplied to DQN."""
        alternatives = []
        for action, ids in enumerate(bank):
            x = self.portfolio_features(features, ids)
            means, radius = self.predictor.predict(predictor_state, x)
            decision = decision_for_slate(
                features,
                ids,
                deepcopy(ledger),
                policy_id=self.identity,
                profile="paired",
                weights=weights,
            )
            vector = settled_reward(
                decision, dict(clicked_item_ids=[], purchased_item_ids=[])
            )["reward_vector"]
            vector["click"] = float(means[:, 0].mean())
            vector["purchase"] = float(means[:, 1].mean())
            selected_prices = [features.prices[features.ids.index(i)] for i in ids]
            require(
                not weights["value"] or all(p is not None for p in selected_prices),
                "Value optimization requires known candidate prices",
            )
            prices = np.array(
                [p if p is not None else 0.0 for p in selected_prices], dtype=float
            )
            scale = decision["value_scale_raw"]
            vector["value"] = float(means[:, 1] @ prices / scale) if scale else 0.0
            coefficients = np.full(
                len(ids), (weights["click"] + weights["purchase"]) / len(ids)
            )
            if scale:
                coefficients += weights["value"] * prices / scale
            bonus = self.config["exploration"] * float(coefficients @ radius)
            # Scalar zero-value weights still leave the click/purchase exploration vector.
            expected = sum(weights[k] * vector[k] for k in OBJECTIVES)
            alternatives.append(
                dict(
                    action=action,
                    expected_reward=expected,
                    exploration_bonus=bonus,
                    score=expected + bonus,
                )
            )
        chosen = max(alternatives, key=lambda row: (row["score"], -row["action"]))
        return chosen["action"], alternatives

    def learn_portfolio(self, predictor_state, ids, frozen_features, action):
        clicked = set(action["clicked_item_ids"]) | set(action["purchased_item_ids"])
        purchased = set(action["purchased_item_ids"])
        require(clicked | purchased <= set(ids), "Feedback contains an unexposed item")
        labels = [[int(i in clicked), int(i in purchased)] for i in ids]
        return self.predictor.update(predictor_state, frozen_features, labels)

    def observe(self, state, decision, action):
        self.validate_state(state)
        require(
            decision["policy_id"] == self.identity
            and decision["feature_names"] == list(FEATURES),
            "Feedback belongs to another policy/feature schema",
        )
        selected = decision["selected"]
        ids = {row["item_id"] for row in selected}
        clicks, purchases = set(action["clicked_item_ids"]), set(
            action["purchased_item_ids"]
        )
        require(clicks | purchases <= ids, "Feedback contains an unexposed item")
        views = clicks | purchases
        updated = deepcopy(state)
        if selected:
            x = [row["features"] for row in selected]
            y = [
                [int(row["item_id"] in views), int(row["item_id"] in purchases)]
                for row in selected
            ]
            updated["predictor"] = self.predictor.update(state["predictor"], x, y)
        updated["settled_requests"] += 1
        receipt = dict(
            slate_reward=settled_reward(decision, action),
            profile_at_display=decision["profile"],
            observations=len(selected),
            clicked=len(clicks),
            viewed=len(views),
            purchased=len(purchases),
            model_observations=updated["predictor"]["observations"],
        )
        return updated, receipt
