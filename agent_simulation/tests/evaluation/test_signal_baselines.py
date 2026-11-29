"""Signal baseline contracts: visible facts, temporal isolation and exact action metrics."""
from copy import deepcopy
import unittest

import numpy as np

from agent_simulation.evaluation.signal_baselines import (
    CUSTOMER_FEATURES, frozen_customer_view, customer_features, seller_features,
    temporal_partitions, threshold_on_dev, request_counts, action_metrics, paired_f1_interval)


class SignalBaselineTests(unittest.TestCase):
    def fixture(self):
        raw={"profile":{"user_id":9},"query":"红鞋","history_cutoff_exclusive":10,
             "short_term_memory":{"search_history":[
                 {"session_id":1,"time_index":1,"clicked_items":[{"item_id":20,"brand_name":"A"}],"purchased_items":[]},
                 {"session_id":2,"time_index":2,"clicked_items":[{"item_id":21,"brand_name":"B"}],"purchased_items":[]}]},
             "behavioral_summary":{"observed_time_index":3,"recent_clicked_item_ids":[20,20,21],
                 "recent_purchased_item_ids":[20],"item_details":[{"item_id":20,"brand_name":"A"},{"item_id":21,"brand_name":"B"}]},
             "displayed_items":[{"item_id":20,"item_title":"红鞋","brand_name":"A"},
                                {"item_id":21,"item_title":"蓝鞋","brand_name":"B"}]}
        audit={"cutoff_exclusive":10,"actor_id":9,"visible_event_ids":["event:1"],
               "visible_snapshot_item_ids":[20]}
        return raw,audit

    def test_exact_frozen_visibility_and_overlapping_counts_not_added(self):
        raw,audit=self.fixture()
        view=frozen_customer_view(raw,audit)
        x=customer_features(view,raw["short_term_memory"]["search_history"])
        self.assertEqual(x.shape,(2,len(CUSTOMER_FEATURES)))
        self.assertEqual(x[0,6],1)
        self.assertEqual(x[1,6],0)
        self.assertEqual(x[1,8],0)
        self.assertEqual(view["prior_interacted_products"]["products"][0]["click_occurrences"],2)

    def test_labels_ids_gate_and_current_price_never_features(self):
        raw,audit=self.fixture()
        baseline=customer_features(frozen_customer_view(raw,audit),[])
        altered=deepcopy(raw)
        altered["target"]={"clicked_item_ids":[21]}
        altered["displayed_items"][0].update(price_raw=987654,gate="explainable")
        self.assertTrue(np.array_equal(baseline,customer_features(frozen_customer_view(altered,audit),[])))

    def test_foreign_or_future_sources_rejected(self):
        raw,audit=self.fixture()
        audit["actor_id"]=77
        with self.assertRaises(ValueError):frozen_customer_view(raw,audit)
        audit["actor_id"]=9;raw["short_term_memory"]["search_history"][0]["time_index"]=10
        with self.assertRaises(ValueError):frozen_customer_view(raw,audit)

    def test_temporal_ties_cannot_cross_boundaries(self):
        times=np.repeat(np.arange(10),3)
        parts=temporal_partitions(times)
        self.assertEqual(set(parts),{"fit","dev","audit"})
        for time in set(times):self.assertEqual(len(set(parts[times==time])),1)
        self.assertLess(max(times[parts=="fit"]),min(times[parts=="dev"]))
        self.assertLess(max(times[parts=="dev"]),min(times[parts=="audit"]))

    def test_threshold_preserves_ties_and_all_negative_abstention(self):
        t=threshold_on_dev([.8,.8,.2],[True,False,False])
        self.assertEqual(t,.8)
        self.assertGreater(threshold_on_dev([.2,.5],[False,False]),.5)

    def test_multi_action_and_purchase_only_metrics_preserved(self):
        y=np.asarray([[1,0],[0,1],[0,0],[0,0]],dtype=bool)
        pred=np.asarray([[1,0],[0,1],[1,0],[0,0]],dtype=bool)
        counts=request_counts(y,pred,[0,2,4])
        result=action_metrics(counts)
        self.assertAlmostEqual(result["pooled_action_micro_f1"],.8)
        self.assertEqual(result["exact_match"],.5)
        self.assertEqual(result["purchase"]["recall"],1.)

    def test_no_action_accuracy_does_not_imply_positive_recall(self):
        y=np.asarray([[1,0],[0,0]],dtype=bool)
        c=request_counts(y,np.zeros_like(y),[0,1,2])
        result=action_metrics(c)
        self.assertEqual(result["exact_match"],.5)
        self.assertEqual(result["pooled_action_micro_f1"],0.)
        self.assertEqual(result["click"]["recall"],0.)

    def test_paired_bootstrap_identical_predictions_zero_delta(self):
        y=np.asarray([[1,0],[0,1]],dtype=bool)
        counts=request_counts(y,y,[0,1,2])
        result=paired_f1_interval(counts,counts,repeats=30)
        self.assertEqual(result["delta"],0)
        self.assertEqual(result["ci95"],[0.,0.])

    def test_seller_excludes_identity_and_keeps_unknown_traffic_missing(self):
        view={"owned_products":[{"item_id":77,"quote":{
            "last_valid_price_raw":100.,"history_observation_count":3,
            "last_valid_quote_time_index":8,"historical_summary":{"median_price_raw":50.}},
            "shop":{"denominator_known_previous_quote":0,"up_products":0,"down_products":0,
                    "latest_ending_time_index":9,"window":{"start_inclusive":1,"end_exclusive":10}},
            "market":{"item_id":77,"category_ids":[1,2,3],"price_raw":{"median":200.},
                      "current_reference":{"observation_index":9},
                      "expanded_price_sample":{"cutoff_exclusive":10}}}]}
        features=seller_features(view)
        self.assertEqual(features["relative_price.own_median"],1)
        self.assertEqual(features["relative_price.market_median"],-.5)
        self.assertFalse(any("item_id" in k or "time_index" in k or "category_ids" in k for k in features))
        self.assertFalse(any("traffic" in k for k in features))
        self.assertFalse(any("cutoff" in k or k.endswith("_index") for k in features))
        self.assertNotIn("shop.up_fraction",features)


class ShortlistBaselineTests(unittest.TestCase):
    def test_visible_base_rates_need_no_hidden_raw_history(self):
        view={"query":"鞋","candidate_context":[{"item_id":1,"attributes":{"item_title":"鞋"}}],
              "history_events":[],"behavior_features":{"history_events":10,
                  "requests_with_clicks":2,"requests_with_purchases":1}}
        x=customer_features(view)
        self.assertAlmostEqual(x[0,-3],np.log1p(10),places=6)
        self.assertAlmostEqual(x[0,-2],.2)
        self.assertAlmostEqual(x[0,-1],.1)
        view["behavior_features"]["requests_with_clicks"]=11
        with self.assertRaises(ValueError):customer_features(view)

    def test_decoder_preserves_all_four_behaviors(self):
        from agent_simulation.evaluation.signal_baselines import shortlist_predictions
        scores=np.asarray([[.1,.1],[.9,.1],[.1,.9],[.9,.9]])
        expected=np.asarray([[0,0],[1,0],[0,1],[1,1]],dtype=bool)
        self.assertTrue(np.array_equal(shortlist_predictions(scores,[0,1,2,3,4]),expected))

    def test_decoder_does_not_mix_items_across_heads(self):
        from agent_simulation.evaluation.signal_baselines import shortlist_predictions
        prediction=shortlist_predictions([[.9,.1],[.1,.95]],[0,2])
        self.assertEqual(prediction.any(axis=1).sum(),1)
        self.assertTrue(prediction[1,1])
        self.assertFalse(prediction[0,0])

    def test_decoder_matches_exhaustive_legal_joint_likelihood(self):
        from agent_simulation.evaluation.signal_baselines import shortlist_predictions
        rng=np.random.default_rng(19)
        for n in range(1,13):
            for _ in range(10):
                p=rng.uniform(.01,.99,(n,2));actions=[np.zeros_like(p,dtype=bool)]
                for item in range(n):
                    for click,purchase in ((1,0),(0,1),(1,1)):
                        a=np.zeros_like(p,dtype=bool);a[item]=[click,purchase];actions.append(a)
                likelihood=[np.where(a,p,1-p).prod() for a in actions]
                expected=actions[int(np.argmax(likelihood))]
                self.assertTrue(np.array_equal(shortlist_predictions(p,[0,n]),expected))

    def test_no_action_wins_exact_tie(self):
        from agent_simulation.evaluation.signal_baselines import shortlist_predictions
        self.assertFalse(shortlist_predictions([[.5,.5],[.5,.5]],[0,2]).any())

    def test_calibration_receives_only_its_own_rows_and_is_deterministic(self):
        from agent_simulation.evaluation.signal_baselines import calibrate_shortlist
        scores=np.asarray([[.8,.1],[.1,.8],[.2,.1],[.6,.6]])
        y=np.asarray([[1,0],[0,1],[0,0],[1,1]],dtype=bool)
        before=scores.copy(),y.copy()
        for objective in ("exact_match","pooled_action_micro_f1"):
            a=calibrate_shortlist(scores,y,[0,1,2,3,4],objective=objective)
            b=calibrate_shortlist(scores,y,[0,1,2,3,4],objective=objective)
            self.assertEqual(a,b)
            self.assertEqual(a["calibration_metrics"]["exact_match"],1.)
        self.assertTrue(np.array_equal(scores,before[0]) and np.array_equal(y,before[1]))

    def test_inner_split_is_label_blind_and_keeps_parent_siblings(self):
        from experiments.shortlist_signal_baselines import split_fit_parents
        parents=[{"request":{"session_id":i,"response_input":{"history_cutoff_exclusive":i//2+1}},
                  "response_scenes":[{"target":"ignored"}]*3} for i in range(20)]
        split=split_fit_parents(parents)
        for i in range(0,20,2):self.assertEqual(split[i],split[i+1])
        times={p["request"]["session_id"]:p["request"]["response_input"]["history_cutoff_exclusive"] for p in parents}
        self.assertLess(max(times[i] for i in split if split[i]=="fit"),
                        min(times[i] for i in split if split[i]=="calibration"))
