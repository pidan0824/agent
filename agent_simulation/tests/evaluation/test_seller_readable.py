"""Readable Seller source projection and backwards compatibility tests; no models."""
from copy import deepcopy
import json
import unittest
from agent_simulation.agents.context.seller_features import with_evidence_id
from agent_simulation.evaluation.seller_readable import mark_readable, readable_view, reference_map, quote_runs, source_blocks
from agent_simulation.evaluation.seller_quality import check_seller_evidence
from agent_simulation.evaluation.seller_context import observed_seller_context
from agent_simulation.tests.evaluation.test_seller_context_projection import fixture
from agent_simulation.tests.evaluation.test_seller_change_context import policy, case
from experiments.cot_sft_pilot import decision_request, quality


def context():
    state, history, features = fixture()
    return observed_seller_context(state, features, history, protocol="seller-change-v1", signal_policy=policy())


def trajectory(c, refs=("[quote]", "[shop]")):
    action = {"prices": [{"item_id": 4, "price_raw": 22}]}
    rationale = {"hypothesis": "预测报价", "evidence": list(refs), "uncertainty": "未来未知"}
    return {"seller_view_version": c["seller_view_version"], "evidence_context": c,
            "rationale": rationale, "final_action": action, "messages": [
                {"role": "user", "content": json.dumps(readable_view(c), ensure_ascii=False)},
                {"role": "assistant", "content": json.dumps({"rationale": rationale, "action": action}, ensure_ascii=False)}]}


class SellerReadableTests(unittest.TestCase):
    def test_projection_counts_gap_and_metadata(self):
        c = context(); v = readable_view(c); p = v["owned_products"][0]
        self.assertEqual(p["quote"]["gap_since_last_observation"], 7)
        self.assertEqual([r["count"] for r in p["quote"]["quote_runs"]], [2,1])
        self.assertNotIn("behavior_features", v)
        self.assertNotIn("signal_policy", v)
        self.assertNotIn("context_protocol", v)
        self.assertNotIn("history_length_note", json.dumps(v))
        self.assertNotIn("traffic", p["quote"])
        self.assertEqual(p["quote"]["quote_runs"][0]["nonzero_observations"],
                         [{"time_index":1,"exposure_records":1},{"time_index":2,"exposure_records":1}])

    def test_unknown_and_zero_behaviors(self):
        rows=[dict(time_index=t,price_raw=p,price_status=s,exposure_records=0,click_records=c)
              for t,p,s,c in [(1,20,"observed",0),(2,0,"unknown",1),(3,20,"observed",0)]]
        runs=quote_runs(rows)
        self.assertEqual([r["count"] for r in runs],[1,1,1])
        self.assertEqual(runs[1]["price_raw"],None)
        self.assertEqual(runs[1]["nonzero_observations"],[{"time_index":2,"click_records":1}])

    def test_missing_market_has_no_reference_and_insufficient_hidden(self):
        c=context();p=c["owned_products"][0]
        p["market_position"]={"status":"missing_category"}
        p["quote_evidence"]["traffic_evidence"]={"exposures":0,"status":"insufficient"}
        p["quote_evidence"]=with_evidence_id(p["quote_evidence"]);c=with_evidence_id(c)
        self.assertNotIn("market",readable_view(c)["owned_products"][0])
        self.assertNotIn("market",reference_map(c))
        self.assertNotIn("traffic",readable_view(c)["owned_products"][0]["quote"])
        self.assertFalse(check_seller_evidence(trajectory(c,("[market]",)))["accepted"])

    def test_readable_alias_pass_and_unknown_alias_rejected(self):
        c=context()
        self.assertTrue(check_seller_evidence(trajectory(c))["accepted"])
        wrong = trajectory(c); wrong["seller_view_version"] = "future-version"
        self.assertFalse(check_seller_evidence(wrong)["accepted"])
        for ref in ("[quote:4]","[S0123456789ab]","[quote] [bogus]"):
            self.assertFalse(check_seller_evidence(trajectory(c,(ref,)))["accepted"])

    def test_sidecar_or_transcript_tampering_rejected(self):
        c=context()
        for tamper in ("message","actor","future","price"):
            t=trajectory(c);t["evidence_context"]=deepcopy(c)
            if tamper=="message":
                t["messages"][0]["content"]="{}"
            else:
                q=t["evidence_context"]["owned_products"][0]["quote_evidence"]
                if tamper=="actor":q["seller_id"]=999
                if tamper=="future":q["last_observed_time_index"]=10
                if tamper=="price":q["last_valid_price_raw"]=123
                t["evidence_context"]["owned_products"][0]["quote_evidence"]=with_evidence_id(q)
                t["evidence_context"]=with_evidence_id(t["evidence_context"])
            self.assertFalse(check_seller_evidence(t)["accepted"],tamper)

    def test_multi_product_names_do_not_collide(self):
        c=context();p=deepcopy(c["owned_products"][0]);p["item_id"]=6
        p["quote_evidence"]["item_id"]=6;p["quote_evidence"]=with_evidence_id(p["quote_evidence"])
        p["same_shop_activity"]["excluded_item_id"]=6;p["same_shop_activity"]=with_evidence_id(p["same_shop_activity"])
        c["owned_products"].append(p);c=with_evidence_id(c)
        aliases=reference_map(c)
        self.assertNotIn("quote",aliases)
        self.assertIn("quote:4",aliases);self.assertIn("quote:6",aliases)

    def test_pilot_request_quality_and_same_direct_view(self):
        c=context();r=case(c)
        req=decision_request(r,"concise");direct=decision_request(r,"direct")
        self.assertEqual(req["messages"][1:],direct["messages"][1:])
        t=trajectory(c)
        self.assertTrue(quality(r,t["final_action"],t["rationale"],t["messages"],"concise")["accepted"])
        changed=deepcopy(r);changed["target"]["prices"][0]["price_raw"]=99999
        self.assertEqual(req,decision_request(changed,"concise"))

    def test_old_unmarked_protocol_still_uses_hashes(self):
        c=context();c.pop("seller_view_version");c=with_evidence_id(c)
        req=decision_request(case(c),"concise")
        self.assertIn("S...",req["messages"][0]["content"])
        self.assertEqual(json.loads(req["messages"][-1]["content"]),c)

    def test_legacy_projection_unchanged(self):
        state,hs,features=fixture()
        c=observed_seller_context(state,features,hs)
        self.assertNotIn("seller_view_version",c)
        self.assertIn("behavior_features",c)

    def test_quote_source_excludes_other_item_and_hidden_blocks(self):
        c=context();p=deepcopy(c["owned_products"][0]);p["item_id"]=6
        p["quote_evidence"]["item_id"]=6;p["quote_evidence"]["last_valid_price_raw"]=987654
        p["quote_evidence"]=with_evidence_id(p["quote_evidence"])
        p["same_shop_activity"]["excluded_item_id"]=6;p["same_shop_activity"]=with_evidence_id(p["same_shop_activity"])
        c["owned_products"].append(p);c=with_evidence_id(c)
        blocks=source_blocks(c)
        text=json.dumps(blocks["quote:4"])
        self.assertNotIn("987654",text)
        self.assertNotIn("market",text)
        self.assertNotIn("traffic_evidence",text)
        self.assertNotIn("signal_policy",text)
        self.assertNotEqual(blocks["quote:4"]["evidence_id"],blocks["quote:6"]["evidence_id"])

    def test_valid_price_detection_matches_history_contract(self):
        rows=[dict(time_index=1,price_raw=float("nan"),price_status="observed"),
              dict(time_index=2,price_raw=True,price_status="observed")]
        self.assertEqual([r["price_raw"] for r in quote_runs(rows)],[None,None])
