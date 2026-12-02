import unittest
from agent_simulation.datasets.selection_policy import load_policy

class PolicyTests(unittest.TestCase):
    def test_default_has_light_filter_and_small_scene_minimums(self):
        p=load_policy()
        self.assertTrue(p['decision_information_filter'])
        self.assertEqual(p['scene_minimum']['query'],{})
        for stage,n in p['fit_budget'].items():
            self.assertLess(sum(p['scene_minimum'][stage].values()),n)

    def test_intervals_cannot_overlap_or_leave_gaps(self):
        for bounds in ([655707,796215],[655709,796215],[800000,700000]):
            p=load_policy();p['time_intervals_inclusive']['dev']=bounds
            with self.assertRaises(ValueError):load_policy(p)

    def test_invalid_minimums_and_types_are_rejected(self):
        for minimum in ({'unknown':1},{'up':-1},{'up':True},{'up':129}):
            p=load_policy();p['scene_minimum']['seller']=minimum
            with self.assertRaises(ValueError):load_policy(p)
        p=load_policy();p['scene_minimum']['query']={'purchase':1}
        with self.assertRaises(ValueError):load_policy(p)
        p=load_policy();p['decision_information_filter']='yes'
        with self.assertRaises(ValueError):load_policy(p)

    def test_old_policy_is_not_silently_reinterpreted(self):
        p=load_policy();p['schema']='cot-selection-policy-v2'
        with self.assertRaises(ValueError):load_policy(p)
