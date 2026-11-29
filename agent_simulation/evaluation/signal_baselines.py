"""CPU baseline features and held-out metrics; no LLM or generation dependencies."""
from collections import Counter
from copy import deepcopy
import math

import numpy as np

from agent_simulation.data.common import require
from agent_simulation.evaluation.customer_gate_audit import FIELDS, feature_signatures
from agent_simulation.evaluation.evidence_assessment import normalized, query_terms

CUSTOMER_RANK_FEATURES = ("position", "relative_position", "log_candidates",
                          "query_coverage", "query_bigram_jaccard", "whole_query_in_title")
CUSTOMER_FEATURES = CUSTOMER_RANK_FEATURES + (
    "history_click", "history_purchase", "history_brand_match", "history_leaf_match",
    "log_prior_requests", "prior_click_request_rate", "prior_purchase_request_rate")


def frozen_customer_view(raw, audit):
    """Restore only the exact previously budgeted event/snapshot IDs, without re-tokenizing."""
    cutoff = raw["history_cutoff_exclusive"]
    require(cutoff == audit["cutoff_exclusive"] and raw["profile"]["user_id"] == audit["actor_id"],
            "Frozen context identity mismatch")
    events = {f'event:{e["session_id"]}': e for e in raw["short_term_memory"]["search_history"]}
    visible = []
    for event_id in audit["visible_event_ids"]:
        e = deepcopy(events[event_id])
        require(e["time_index"] < cutoff, "Future Customer event")
        e["event_id"] = event_id
        visible.append(e)
    summary = raw.get("behavioral_summary") or {}
    products = {p["item_id"]: p for p in summary.get("item_details", [])}
    counts = [Counter(summary.get(k, [])) for k in
              ("recent_clicked_item_ids", "recent_purchased_item_ids")]
    shown = []
    if audit["visible_snapshot_item_ids"]:
        require(summary["observed_time_index"] < cutoff, "Future Customer snapshot")
    for item in audit["visible_snapshot_item_ids"]:
        p = deepcopy(products[item])
        p.update(click_occurrences=counts[0][item], purchase_occurrences=counts[1][item])
        shown.append(p)
    return {"query": raw["query"], "history_events": visible,
            "prior_interacted_products": {"products": shown},
            "candidate_context": [{"item_id": p["item_id"], "attributes":
                {k: p[k] for k in FIELDS if p.get(k) is not None}} for p in raw["displayed_items"]]}


def bigrams(text):
    text = normalized(text).replace(" ", "")
    return {text[i:i+2] for i in range(len(text)-1)} if len(text)>1 else set(text)


def customer_features(view, prior=None):
    """Gate signals plus lexical ranking/order and the three visible behavior counts.

    IDs, cutoff, target, stratum and gate decision never enter numeric features.
    Current candidate prices are deliberately excluded; this is a signal diagnostic,
    not an exhaustive encoding or an information-theoretic context upper bound.
    """
    signatures = feature_signatures(view)
    candidates = view["candidate_context"]
    n = len(candidates)
    terms, query_grams = query_terms(view["query"]), bigrams(view["query"])
    query = normalized(view["query"]).strip()
    if prior is None:
        # New experiments must consume the exact model-visible compact counts.
        counts = view["behavior_features"]
        history_n = counts["history_events"]
        clicks, purchases = (counts[k] for k in ("requests_with_clicks", "requests_with_purchases"))
        require(0 <= clicks <= history_n and 0 <= purchases <= history_n, "Invalid visible base rates")
        rates = [count/history_n if history_n else 0. for count in (clicks,purchases)]
    else:
        # Preserve the older full-exposure experiment API and saved results.
        history_n = len(prior)
        rates = [sum(bool(e.get(k)) for e in prior)/history_n if history_n else 0.
                 for k in ("clicked_items", "purchased_items")]
    features = []
    for rank, p in enumerate(candidates):
        sig = signatures[p["item_id"]]
        title = normalized(p["attributes"].get("item_title", ""))
        title_grams = bigrams(title)
        union = title_grams | query_grams
        features.append([rank+1, rank/max(1,n-1), math.log1p(n),
            len(sig[4])/len(terms) if terms else 0.,
            len(title_grams & query_grams)/len(union) if union else 0.,
            float(bool(query) and query in title), *map(float, sig[:4]),
            math.log1p(history_n), *rates])
    return np.asarray(features, dtype=np.float32)


def seller_features(view):
    """Numeric summaries solely from validated quote/shop/market visible blocks."""
    require(len(view["owned_products"]) == 1, "Single-product Seller baseline required")
    p = view["owned_products"][0]
    q, shop, market = p["quote"], p["shop"], p.get("market", {})
    result = {}
    def numeric(prefix, node):
        if isinstance(node, dict):
            for key,value in node.items():
                if (key in ("item_id","seller_id","category_ids","reference","window")
                        or "time_index" in key or "observation_range" in key
                        or "cutoff" in key or key.endswith("_index")):
                    continue
                numeric(prefix+"."+key, value)
        elif type(node) in (int,float,bool) and math.isfinite(node):
            result[prefix] = float(node)
    for key in ("history_observation_count","valid_quote_observation_count","prior_change_count",
                "observations_since_last_change","gap_since_last_observation","historical_summary",
                "traffic","business_snapshot"):
        numeric("quote."+key,q.get(key))
    numeric("shop",shop)
    numeric("market",market)
    change = q.get("last_change") or {}
    numeric("last_change",change)
    price = q["last_valid_price_raw"]
    result["quote.log_last_price"] = math.log(price)
    for name,den in (("own_median",q.get("historical_summary",{}).get("median_price_raw")),
                     ("market_median",market.get("price_raw",{}).get("median")),
                     ("market_reference_median",market.get("historical_reference",{}).get("median"))):
        if den and den>0:
            result["relative_price."+name] = price/den-1
    denominator = shop["denominator_known_previous_quote"]
    if denominator:
        result["shop.up_fraction"] = shop["up_products"]/denominator
        result["shop.down_fraction"] = shop["down_products"]/denominator
    # Aggregate displayed run counts; do not infer zero traffic for omitted values.
    runs = q.get("quote_runs",[])
    result["quote.displayed_runs"] = len(runs)
    return result


def temporal_partitions(times, fit_fraction=.6, dev_fraction=.2):
    """Whole time ties stay together; partitions are defined without targets."""
    times = np.asarray(times)
    unique = np.sort(np.unique(times))
    require(len(unique)>=3, "At least three decision times required")
    a = unique[min(len(unique)-2, max(1,int(len(unique)*fit_fraction)))]
    b = unique[min(len(unique)-1, max(2,int(len(unique)*(fit_fraction+dev_fraction))))]
    result = np.where(times<a,"fit",np.where(times<b,"dev","audit"))
    require(set(result)=={"fit","dev","audit"}, "Empty temporal partition")
    return result


def threshold_on_dev(scores, labels):
    """Exact best dev micro-F1 threshold; tied scores cannot be split."""
    scores, labels = np.asarray(scores), np.asarray(labels,dtype=bool)
    require(len(scores)==len(labels) and len(scores)>0 and np.all(np.isfinite(scores)),
            "Bad development arrays")
    order = np.argsort(-scores,kind="stable")
    s, y = scores[order], labels[order]
    ends = np.r_[np.flatnonzero(s[:-1]!=s[1:]),len(s)-1]
    tp = np.cumsum(y)[ends]
    denom = ends+1+sum(y)
    f1 = np.divide(2*tp,denom,out=np.zeros(len(tp),dtype=float),where=denom>0)
    best = int(np.argmax(f1))
    # On an all-negative dev set abstaining is explicit; never inspect audit labels.
    return float(s[ends[best]]) if f1[best]>0 else float(np.max(scores)+1)


def request_counts(labels, predictions, offsets):
    """Per-original-request sufficient statistics for paired cluster bootstrap."""
    labels,predictions = np.asarray(labels,dtype=bool),np.asarray(predictions,dtype=bool)
    require(labels.shape==predictions.shape and labels.ndim==2 and labels.shape[1]==2,
            "Expected independent click/purchase heads")
    tp = np.add.reduceat((labels & predictions).astype(np.int64),offsets[:-1],axis=0)
    fp = np.add.reduceat((~labels & predictions).astype(np.int64),offsets[:-1],axis=0)
    fn = np.add.reduceat((labels & ~predictions).astype(np.int64),offsets[:-1],axis=0)
    return np.stack([tp,fp,fn],axis=1)


def action_metrics(counts):
    totals = counts.sum(axis=0)
    def head(v):
        tp,fp,fn = map(float,v)
        return {"micro_f1":2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.,
                "precision":tp/(tp+fp) if tp+fp else None,
                "recall":tp/(tp+fn) if tp+fn else None,
                "tp":int(tp),"fp":int(fp),"fn":int(fn)}
    pooled = counts.sum(axis=2)
    den = 2*pooled[:,0]+pooled[:,1]+pooled[:,2]
    scene_f1 = np.divide(2*pooled[:,0],den,out=np.ones(len(den)),where=den>0)
    return {"requests":len(counts),"pooled_action_micro_f1":head(totals.sum(axis=1))["micro_f1"],
            "exact_match":float(np.mean(pooled[:,1]+pooled[:,2]==0)),
            "scene_macro_f1_empty_match_one":float(np.mean(scene_f1)),
            "click":head(totals[:,0]),"purchase":head(totals[:,1])}


def paired_f1_interval(a,b,seed=20261129,repeats=1000):
    """Paired bootstrap over original requests, never independent candidate rows."""
    require(len(a)==len(b) and len(a)>0,"Paired requests required")
    rng=np.random.default_rng(seed)
    def f1(v):
        tp,fp,fn=v.sum(axis=(0,2))
        return 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.
    delta=[]
    for _ in range(repeats):
        indices=rng.integers(0,len(a),len(a))
        delta.append(f1(a[indices])-f1(b[indices]))
    return {"delta":float(f1(a)-f1(b)),"ci95":[float(x) for x in np.quantile(delta,[.025,.975])],
            "resampling_unit":"original_request","repeats":repeats}

# Fixed before reading shortlist holdout results; tune on the calibration partition only.
SHORTLIST_BIAS_GRID = (-6., -3., -1.5, 0., 1.5, 3., 6.)


def shortlist_predictions(scores, offsets, bias=(0., 0.)):
    """MAP over exactly 1+3N legal actions: none or one item with either/both heads."""
    scores = np.asarray(scores, dtype=float)
    offsets = np.asarray(offsets, dtype=int)
    require(scores.ndim == 2 and scores.shape[1] == 2 and np.isfinite(scores).all()
            and np.all((scores >= 0) & (scores <= 1)), "Expected two probability heads")
    require(offsets[0] == 0 and offsets[-1] == len(scores) and np.all(np.diff(offsets)>0),
            "Invalid shortlist offsets")
    p = np.clip(scores,1e-6,1-1e-6)
    logits = np.log(p/(1-p)) + np.asarray(bias)
    result = np.zeros_like(scores,dtype=bool)
    for a,b in zip(offsets[:-1],offsets[1:]):
        gains = np.column_stack((logits[a:b,0],logits[a:b,1],logits[a:b].sum(axis=1)))
        best = int(np.argmax(np.r_[0.,gains.ravel()]))
        if best:
            item,action = divmod(best-1,3)
            result[a+item,0] = action in (0,2)
            result[a+item,1] = action in (1,2)
    return result


def calibrate_shortlist(scores, labels, offsets, *, objective):
    """Receives calibration rows only; no access to holdout labels or scores."""
    require(objective in ("exact_match","pooled_action_micro_f1"), "Unknown calibration objective")
    best = None
    secondary = "pooled_action_micro_f1" if objective == "exact_match" else "exact_match"
    for click in SHORTLIST_BIAS_GRID:
        for purchase in SHORTLIST_BIAS_GRID:
            prediction = shortlist_predictions(scores,offsets,(click,purchase))
            metrics = action_metrics(request_counts(labels,prediction,offsets))
            key = (metrics[objective],metrics[secondary])
            if best is None or key > best[0]:
                best = (key,(click,purchase),metrics)
    return {"bias":list(best[1]),"calibration_metrics":best[2],"objective":objective}
