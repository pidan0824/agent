import itertools
import unittest
import numpy as np
from agent_simulation.training.population_rewards import PopulationObjective,joint_scores


def action(buy):
    return dict(clicked_item_ids=[],purchased_item_ids=[1] if buy else [])


def case(key,buy):
    return dict(case_id=key,stage="response",candidate_item_ids=[1,2],target=action(buy))


def scored(buy,target):
    value=float(buy==target)
    return dict(action=action(buy),valid=True,contract_valid=True,individual=value,reward=value)


class PopulationCreditTests(unittest.TestCase):
    def objective(self,targets=(1,0)):
        return PopulationObjective([case(str(i),t) for i,t in enumerate(targets)],
            dict(metrics=["purchase_count"],group_weights={"overall":1.}))

    def test_candidate_contribution_and_no_variation(self):
        obj=self.objective()
        credits,_,_=obj.candidate_credit([[action(0),action(1)],[action(0),action(0)]])
        np.testing.assert_allclose(credits,[[-.25,.25],[0,0]])
        np.testing.assert_allclose(credits.sum(axis=1),0)

    def test_mapping_and_individual_control(self):
        obj=self.objective()
        ids=["1","1","0","0"]
        rows=[scored(0,0),scored(0,0),scored(0,1),scored(1,1)]
        out,_=joint_scores(obj,ids,rows,individual_weight=1.,generations=2)
        self.assertEqual([r["reward"] for r in out],[1,1,0,1])
        joint,_=joint_scores(obj,ids,rows,individual_weight=.5,generations=2)
        np.testing.assert_allclose([r["reward"] for r in joint],[.5,.5,-.125,.625])

    def test_world_distance_not_pooled_candidate_distribution(self):
        obj=self.objective()
        rows=[dict(case_id=str(i),**scored(k,1-i)) for i in range(2) for k in [0,1]]
        report=obj.report(rows)
        self.assertAlmostEqual(report["distance"],.25)
        self.assertEqual(report["world_distances"],[.25,.25])

    def test_invalid_cohort_remains_visible(self):
        obj=self.objective()
        rows=[scored(0,1),scored(1,1),scored(0,0),scored(0,0)]
        rows[0].update(valid=False,action=None,individual=0.,reward=-1)
        out,diagnostic=joint_scores(obj,["0","0","1","1"],rows,individual_weight=.5,generations=2)
        self.assertFalse(diagnostic["population_available"])
        self.assertEqual(len(out),4)
        self.assertEqual(out[0]["reward"],-1)
        self.assertTrue(all(r["population_credit"]==0 for r in out))

    def test_incomplete_callback_fails_visibly(self):
        with self.assertRaises(ValueError):
            joint_scores(self.objective(),["0","0"],[scored(0,1)]*2,individual_weight=.5,generations=2)

    def test_enumerated_policy_gradient_matches_joint_objective(self):
        obj=self.objective()
        p=np.array([.3,.7]);targets=np.array([1,0]);lam=.6
        def value(bits):
            return lam*np.mean(bits==targets)-(1-lam)*obj.distance(obj.encoded([action(x) for x in bits]))
        exact=np.zeros(2)
        for bits in itertools.product([0,1],repeat=2):
            a=np.array(bits);prob=np.prod(np.where(a,p,1-p))
            exact+=prob*value(a)*(a-p)
        estimated=np.zeros(2)
        for bits in itertools.product([0,1],repeat=4):
            a=np.array(bits).reshape(2,2);prob=np.prod(np.where(a,p[:,None],1-p[:,None]))
            credit,_,_=obj.candidate_credit([[action(v) for v in row] for row in a])
            rewards=lam*(a==targets[:,None])+(1-lam)*credit
            advantages=rewards-rewards.mean(axis=1,keepdims=True)
            estimated+=prob*np.mean(advantages*(a-p[:,None]),axis=1)/2
        np.testing.assert_allclose(estimated,exact*.5,atol=1e-12)
