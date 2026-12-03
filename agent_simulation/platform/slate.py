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
from agent_simulation.platform.slate_rewards import OBJECTIVES, settled_reward
from agent_simulation.platform.slate_features import FEATURES, SlateFeatures, attention

PROTOCOL = "contextual-slate-v1"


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
                set(profile) == set(OBJECTIVES)
                and all(
                    type(w) in (int, float) and math.isfinite(w) and w >= 0
                    for w in profile.values()
                )
                and math.isclose(sum(profile.values()), 1.0),
                "Reward weights must be nonnegative and sum to one",
            )
        self.config = deepcopy(config)
        self.identity = PROTOCOL + ":" + canonical_digest(config)
        prior = np.zeros((len(FEATURES), 2))
        prior[FEATURES.index("ranking_score")] = [1.0, config["purchase_prior_scale"]]
        self.predictor = LinearRewards(prior, config["ridge"])

    @classmethod
    def load(cls, path):
        return cls(json.loads(Path(path).read_text()))

    def initial_state(self):
        return dict(
            protocol=PROTOCOL,
            identity=self.identity,
            profile=self.config["default_profile"],
            predictor=self.predictor.initial_state(),
            exposure={},
            target_exposure={},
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

    def select(self, context, ranked, top_k, state):
        self.validate_state(state)
        updated = deepcopy(state)
        weights = self.config["profiles"][state["profile"]]
        features = SlateFeatures(context, ranked)
        count = min(top_k, len(ranked))
        eligible = sorted(set(features.sellers))
        budget = sum(attention(i) for i in range(count))
        # Each query allocates opportunity only among its recalled eligible sellers.
        for seller in eligible:
            updated["target_exposure"][seller] = updated["target_exposure"].get(
                seller, 0.0
            ) + budget / len(eligible)
        selected, decisions = [], []
        while len(selected) < count:
            remaining = [i for i in range(len(ranked)) if i not in selected]
            x, redundancy = features.at_position(remaining, selected)
            means, radius = self.predictor.predict(state["predictor"], x)
            position_weight = attention(len(selected))
            alternatives = []
            for j, i in enumerate(remaining):
                seller = features.sellers[i]
                before = updated["exposure"].get(seller, 0.0) - updated["target_exposure"][seller]
                gain = (abs(before) - abs(before + position_weight)) / position_weight
                vector = dict(
                    click=float(means[j, 0]),
                    purchase=float(means[j, 1]),
                    diversity=1 - float(redundancy[i]),
                    fairness=(gain + 1) / 2,
                )
                # Simultaneous per-head optimism; deterministic objectives have no bonus.
                bonus = (
                    self.config["exploration"]
                    * (weights["click"] + weights["purchase"])
                    * float(radius[j])
                )
                total = sum(weights[k] * vector[k] for k in OBJECTIVES) + bonus
                alternatives.append((total, i, j, vector, bonus))
            total, i, j, vector, bonus = max(
                alternatives, key=lambda a: (a[0], -features.ids[a[1]])
            )
            seller = features.sellers[i]
            updated["exposure"][seller] = updated["exposure"].get(seller, 0.0) + position_weight
            decisions.append(
                dict(
                    item_id=features.ids[i],
                    seller_id=int(seller),
                    position=len(selected),
                    exposure_weight=position_weight,
                    features=x[j].tolist(),
                    rewards=vector,
                    exploration_bonus=bonus,
                    score=total,
                )
            )
            selected.append(i)
        updated["displayed_requests"] += 1
        trace = dict(
            protocol=PROTOCOL,
            policy_id=self.identity,
            profile=state["profile"],
            weights=deepcopy(weights),
            feature_names=list(FEATURES),
            selected=decisions,
            eligible_sellers=list(map(int, eligible)),
            observations_before=state["predictor"]["observations"],
            selection="experimental_greedy_multiobjective_ucb",
            propensity=1.0,
        )
        return [features.ids[i] for i in selected], trace, updated

    def observe(self, state, decision, action):
        self.validate_state(state)
        require(
            decision["policy_id"] == self.identity and decision["feature_names"] == list(FEATURES),
            "Feedback belongs to another policy/feature schema",
        )
        selected = decision["selected"]
        ids = {row["item_id"] for row in selected}
        clicks, purchases = set(action["clicked_item_ids"]), set(action["purchased_item_ids"])
        require(clicks | purchases <= ids, "Feedback contains an unexposed item")
        views = clicks | purchases
        updated = deepcopy(state)
        if selected:
            x = [row["features"] for row in selected]
            y = [
                [int(row["item_id"] in views), int(row["item_id"] in purchases)] for row in selected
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
