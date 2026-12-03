import unittest
from agent_simulation.evaluation.population_fidelity import cohort_report


def customer(key, clicked, group="a"):
    return dict(case_id=key,stage="response",candidate_item_ids=[1,2],
                target=dict(clicked_item_ids=clicked,purchased_item_ids=[]),
                source_input={"profile":{"age_bucket":group}})


def row(case,clicked,**extra):
    return dict(case_id=case["case_id"],action=dict(clicked_item_ids=clicked,purchased_item_ids=[]),
                individual=0.,valid=True,contract_valid=True,**extra)


class PopulationFidelityTests(unittest.TestCase):
    def test_same_mean_different_distribution(self):
        cases=[customer("a",[]),customer("b",[1,2])]
        result=cohort_report(cases,[row(c,[1]) for c in cases])
        metric=result["population"]["overall"]["metrics"]["viewed_count"]
        self.assertEqual(metric["observed_mean"],metric["predicted_mean_valid_only"])
        self.assertEqual(metric["wasserstein"],1)
        self.assertEqual(metric["normalized_wasserstein"],.5)

    def test_group_swapping_detected_despite_matching_total_distribution(self):
        cases=[customer("a",[],"young"),customer("b",[1,2],"older")]
        report=cohort_report(cases,[row(cases[0],[1,2]),row(cases[1],[])])["population"]
        self.assertEqual(report["overall"]["metrics"]["viewed_count"]["wasserstein"],0)
        for group in report["groups"]["age_bucket"].values():
            self.assertEqual(group["metrics"]["viewed_count"]["wasserstein"],2)

    def test_sampling_count_does_not_change_case_weights(self):
        cases=[customer("a",[]),customer("b",[1,2])]
        rows=[row(cases[0],[]) for _ in range(4)]+[row(cases[1],[1,2])]
        metric=cohort_report(cases,rows)["population"]["overall"]["metrics"]["viewed_count"]
        self.assertEqual(metric["wasserstein"],0)

    def test_invalid_output_is_not_no_action(self):
        case=customer("a",[])
        r=row(case,[]);r.update(action=None,valid=False,contract_valid=False)
        report=cohort_report([case],[r])
        self.assertEqual(report["valid_rate"],0)
        self.assertIsNone(report["population"]["overall"]["metrics"]["viewed_count"]["wasserstein"])

    def test_purchase_implied_view_is_explicit_and_cvr_denominator_is_exposure(self):
        case=customer("a",[]);case["target"]["purchased_item_ids"]=[1]
        r=row(case,[]);r["action"]=case["target"]
        metrics=cohort_report([case],[r])["population"]["overall"]["metrics"]
        self.assertEqual(metrics["logged_ctr"]["observed_mean"],0)
        self.assertEqual(metrics["purchase_implied_ctr"]["observed_mean"],.5)
        self.assertEqual(metrics["exposure_cvr"]["observed_mean"],.5)

    def test_seller_large_change_is_not_clipped_and_uses_previous_price_group(self):
        case=dict(case_id="s",stage="seller",previous_prices={"1":100},
                  target={"prices":[{"item_id":1,"price_raw":100}]})
        r=dict(case_id="s",action={"prices":[{"item_id":1,"price_raw":800}]},
               individual=0.,valid=True,contract_valid=True)
        pop=cohort_report([case],[r])["population"]
        m=pop["overall"]["metrics"]["log_price_change"]
        self.assertAlmostEqual(m["normalized_wasserstein"],3)
        self.assertFalse(m["normalized_bounded_0_1"])
        self.assertIn("2",pop["groups"]["previous_price_decade"])

    def test_missing_prediction_is_visible(self):
        with self.assertRaises(ValueError):
            cohort_report([customer("a",[])],[])
