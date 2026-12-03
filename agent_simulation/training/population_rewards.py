"""Current-rollout counterfactual credit for a declared distribution objective."""
from collections import defaultdict
import math
import numpy as np
from scipy.stats import wasserstein_distance
from agent_simulation.data.common import require
from agent_simulation.evaluation.population_fidelity import features, strata, distribution_normalizers


class PopulationObjective:
    def __init__(self, cases, spec):
        require(cases and len({c["case_id"] for c in cases}) == len(cases), "Unique cohort cases required")
        self.cases = list(cases)
        self.ids = [c["case_id"] for c in cases]
        self.metrics = tuple(spec["metrics"])
        group_weights = spec["group_weights"]
        require(self.metrics and len(set(self.metrics)) == len(self.metrics), "Distinct population metrics required")
        require(all(math.isfinite(w) and w >= 0 for w in group_weights.values())
                and math.isclose(sum(group_weights.values()), 1.), "Group weights must sum to one")
        scales = distribution_normalizers(cases)
        targets = [features(c, c["target"]) for c in cases]
        groups = [strata(c) for c in cases]
        self.terms = []
        self.spec = dict(metrics=list(self.metrics),group_weights=dict(group_weights),normalizers=scales)
        for group, weight in group_weights.items():
            partitions = defaultdict(list)
            for i in range(len(cases)):
                partitions["all" if group == "overall" else groups[i][group]].append(i)
            for indices in partitions.values():
                for metric in self.metrics:
                    values = [v for i in indices for v in targets[i][metric]]
                    weights = [1/len(targets[i][metric]) for i in indices for _ in targets[i][metric]]
                    self.terms.append((weight*len(indices)/len(cases)/len(self.metrics),
                                       indices,metric,scales.get(metric,1.),values,weights))

    def encoded(self, actions):
        require(len(actions) == len(self.cases), "Action cohort size changed")
        return [features(c,a) for c,a in zip(self.cases,actions,strict=True)]

    def distance(self, encoded):
        total = 0.
        for weight,indices,metric,scale,target,tw in self.terms:
            values = [v for i in indices for v in encoded[i][metric]]
            pw = [1/len(encoded[i][metric]) for i in indices for _ in encoded[i][metric]]
            total += weight * wasserstein_distance(target,values,u_weights=tw,v_weights=pw) / scale
        return float(total)

    def candidate_credit(self, actions):
        """actions[B][G]; other-agent worlds are identical for each own candidate."""
        n = len(self.cases)
        require(len(actions) == n and len({len(a) for a in actions}) == 1 and len(actions[0]) > 1,
                "Complete equal-size candidate groups required")
        g = len(actions[0])
        encoded = [[features(case,a) for a in choices] for case,choices in zip(self.cases,actions,strict=True)]
        worlds = [[encoded[i][k] for i in range(n)] for k in range(g)]
        distances = np.zeros((n,g))
        for i in range(n):
            for j in range(g):
                distances[i,j] = np.mean([
                    self.distance([encoded[i][j] if u == i else world[u] for u in range(n)])
                    for world in worlds])
        credit = n*(distances.mean(axis=1,keepdims=True)-distances)
        return credit, distances, [self.distance(w) for w in worlds]

    def report(self, rows):
        by_id = defaultdict(list)
        for row in rows:
            require(row["case_id"] in self.ids, "Unknown population case")
            by_id[row["case_id"]].append(row)
        require(set(by_id) == set(self.ids) and len({len(v) for v in by_id.values()}) == 1,
                "Population worlds require all cases and equal sample counts")
        available = all(r["valid"] and r["action"] is not None for r in rows)
        worlds = []
        if available:
            for k in range(len(by_id[self.ids[0]])):
                actions = [by_id[key][k]["action"] for key in self.ids]
                worlds.append(self.distance(self.encoded(actions)))
        return dict(protocol="cohort-fidelity-v1",available=available,spec=self.spec,
                    distance=float(np.mean(worlds)) if worlds else None,world_distances=worlds)


def joint_scores(objective, case_ids, scored, *, individual_weight, generations):
    """Return caller-order rewards; unavailable cohorts remain visible, never filtered."""
    require(0 <= individual_weight <= 1, "Individual weight outside [0,1]")
    by_id = defaultdict(list)
    for index, key in enumerate(case_ids):
        by_id[key].append(index)
    require(set(by_id) == set(objective.ids) and all(len(v) == generations for v in by_id.values()),
            "Reward callback must receive the complete frozen cohort")
    available = all(r["valid"] and r["action"] is not None for r in scored)
    credits = np.zeros((len(objective.ids),generations))
    distances = np.full_like(credits,np.nan)
    world_distances = []
    if available:
        actions = [[scored[j]["action"] for j in by_id[key]] for key in objective.ids]
        credits,distances,world_distances = objective.candidate_credit(actions)
    result = [None]*len(scored)
    for i,key in enumerate(objective.ids):
        for k,index in enumerate(by_id[key]):
            base = scored[index]
            reward = individual_weight*base["individual"]+(1-individual_weight)*float(credits[i,k]) if base["valid"] else -1.
            result[index] = dict(**{name:value for name,value in base.items() if name != "reward"},
                reward=reward,population_credit=float(credits[i,k]),
                candidate_distance=float(distances[i,k]) if available else None,
                population_available=available)
    return result,dict(population_available=available,world_distances=world_distances,
        mean_distance=float(np.mean(world_distances)) if world_distances else None,
        population_nonzero_groups=int(np.sum(np.ptp(credits,axis=1)>1e-12)),
        individual_nonzero_groups=int(sum(np.ptp([scored[j]["individual"] for j in by_id[key]])>1e-12 for key in objective.ids)))
