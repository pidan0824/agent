from copy import deepcopy
import math
import unittest
from agent_simulation.datasets.selection_policy import load_policy,coverage_slots,variant_name

class PolicyTests(unittest.TestCase):
    def test_current_policy_has_no_quality_or_scene_quotas(self):
        p=load_policy()
        self.assertNotIn('quality_enabled',p)
        self.assertNotIn('stages',p)
        self.assertEqual(p['default_coverage_fraction'],0)
        self.assertEqual(coverage_slots(128,.1),13)
        self.assertEqual(coverage_slots(256,.1),26)

    def test_intervals_cannot_overlap_or_leave_hidden_gaps(self):
        for bounds in ([655707,796215],[655709,796215],[800000,700000]):
            p=load_policy();p['time_intervals_inclusive']['dev']=bounds
            with self.assertRaises(ValueError):load_policy(p)

    def test_fractions_and_budgets_are_finite_and_include_control(self):
        for value in ([.1,.2],[0,float('nan')],[0,-.1],[0,1],[0,.1,.1],[True,0]):
            p=load_policy();p['coverage_fractions']=value
            with self.assertRaises(ValueError):load_policy(p)
        p=load_policy();p['fit_budget']['response']=0
        with self.assertRaises(ValueError):load_policy(p)

    def test_legacy_quota_is_rejected_instead_of_ignored(self):
        p=load_policy();p['quality_enabled']=False
        with self.assertRaises(ValueError):load_policy(p)
        p=load_policy();p['schema']='cot-selection-policy-v1'
        with self.assertRaises(ValueError):load_policy(p)

    def test_variants_have_distinct_stable_names(self):
        names=[variant_name(x) for x in [0,.1,.2,.01]]
        self.assertEqual(len(names),len(set(names)))
        self.assertEqual(names[0],'natural')
