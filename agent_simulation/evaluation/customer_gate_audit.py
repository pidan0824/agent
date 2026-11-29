"""Offline full-exposure gating for selected Customer requests; no model clients."""
from collections import Counter, defaultdict
from copy import deepcopy

from agent_simulation.data.common import require
from agent_simulation.evaluation.customer_context import CurationTools, history_relevance, select_history
from agent_simulation.evaluation.customer_evidence import attach_sources
from agent_simulation.evaluation.customer_readable import budget_readable, readable_view, validate_sources
from agent_simulation.evaluation.evidence_assessment import history_index, known, normalized, query_terms

VERSION = "customer-full-exposure-gate-v1"
FIELDS = ("item_title", "brand_name", "category_level3_name")
FAMILIES = ("same_id_history_click", "same_id_history_purchase", "exclusive_history_brand_name",
            "exclusive_history_category_level3_name", "exclusive_query_term")


def audit_view(response_input, tokenizer, *, history_budget=2048, history_limit=10):
    """Reuse exact history selection/budget, projecting irrelevant candidate transport.

    Candidate facts never enter history token cost. Only current IDs that occur in
    snapshot details affect snapshot priority. Keep those IDs as placeholders for
    budget_readable, then restore ALL original candidates' gate attributes.
    Price is not a gate signal and no current quote is used.
    """
    binding = CurationTools({"response_input": response_input}, "response", mode="fixed",
        response_context_protocol="readable-v1", readable_stage="C", readable_history_policy="budgeted",
        history_token_budget=history_budget, history_limit=history_limit, tokenizer=tokenizer)
    context = binding._base_context()
    relevance = history_relevance(binding.context) if len(binding.history)>history_limit else lambda e: None
    selected = select_history(binding.history, history_limit, relevance, budgeted=True)
    context["observed_history"] = deepcopy(selected)
    candidates = response_input["displayed_items"]
    ids = {p["item_id"] for p in candidates}
    require(len(ids)==len(candidates) and ids, "Empty or duplicate original exposure")
    details = context.get("behavioral_summary", {}).get("item_details", [])
    priority_ids = sorted(ids & {p["item_id"] for p in details})
    context["displayed_items"] = [{"item_id":i, "item_title":""} for i in priority_ids]
    context = attach_sources(context)
    context["readable_stage"]="C"
    context = budget_readable(context, tokenizer=tokenizer, budget=history_budget, event_limit=history_limit)
    validate_sources(context)
    view = readable_view(context)
    view["candidate_context"] = [{"item_id":p["item_id"], "attributes":{
        field:p[field] for field in FIELDS if p.get(field) is not None}} for p in candidates]
    return view, {"history_tokens":context["readable_history_tokens"],
        "visible_history_events":len(view["history_events"]),
        "visible_snapshot_products":len(view.get("prior_interacted_products",{}).get("products",[])),
        "visible_event_ids":[e["event_id"] for e in view["history_events"]],
        "visible_snapshot_item_ids":[p["item_id"] for p in view.get("prior_interacted_products",{}).get("products",[])],
        "actor_id":context["evidence_actor_id"],"cutoff_exclusive":context["history_cutoff_exclusive"],
        "all_sources_prior_and_owned":True}


def feature_signatures(view):
    index = history_index(view)
    past = {field:{normalized(a[field]) for h in index.values() if h["click"] or h["purchase"]
                    for a in h["attributes"] if known(a.get(field))}
            for field in ("brand_name","category_level3_name")}
    terms = query_terms(view.get("query",""))
    result={}
    for product in view["candidate_context"]:
        item=product["item_id"];a=product["attributes"]
        title=normalized(a.get("item_title",""))
        brand=known(a.get("brand_name")) and normalized(a["brand_name"]) in past["brand_name"]
        category=known(a.get("category_level3_name")) and normalized(a["category_level3_name"]) in past["category_level3_name"]
        result[item]=(bool(index.get(item,{}).get("click")),bool(index.get(item,{}).get("purchase")),
                      bool(brand),bool(category),frozenset(t for t in terms if t in title))
    return result


def gate_request(view, target):
    """Same contrast criterion as evidence-assessment-v1, extended to multiple positives.

    All observed positives are protected: none can be treated as another positive's
    distractor. Parent explainable requires every observed positive to pass.
    Fingerprint buckets exactly avoid exhaustive candidate-pair enumeration.
    """
    features=feature_signatures(view)
    positives=set(target["clicked_item_ids"]+target["purchased_item_ids"])
    require(positives <= features.keys(), "Observed action absent from original exposure")
    negatives=set(features)-positives
    buckets=defaultdict(list)
    for item in sorted(negatives):
        buckets[features[item]].append(item)
    family_counts=[Counter(signature[i] for item,signature in features.items() if item in negatives) for i in range(5)]
    term_counts=Counter(t for item in negatives for t in features[item][4])
    signals=set()
    if not positives:
        first=next(iter(features))
        witness=next((item for item in features if features[item]!=features[first]),None)
        if witness is not None:
            signals={FAMILIES[i] for i in range(5) if len({sig[i] for sig in features.values()})>1}
        status="explainable" if witness is not None else "ambiguous"
        return {"protocol":VERSION,"status":status,
            "reason":"no_action_candidate_contrast_exists" if witness is not None else "no_action_no_candidate_contrast",
            "positive_count":0,"negative_count":len(negatives),"explainable_positive_count":0,
            "positive_items":[],"signal_kinds":sorted(signals),
            "contrast_witness_ids":[first,witness] if witness is not None else [],
            "no_action_cause_established":False}
    decisions=[]
    for item in sorted(positives):
        sig=features[item]
        equivalent=buckets.get(sig,[])
        counts={FAMILIES[i]:len(negatives)-family_counts[i][sig[i]] for i in range(5)} if negatives else {}
        present={k for k,v in counts.items() if v>0}
        signals.update(present)
        supporting={FAMILIES[i]:len(negatives)-family_counts[i][True] for i in range(4) if sig[i] and negatives}
        supporting_terms=[t for t in sorted(sig[4]) if term_counts[t]<len(negatives)]
        has_support=any(supporting.values()) or bool(supporting_terms)
        if negatives:
            passed=not equivalent
            reason="distinguishable_from_all_nonpositive_candidates" if passed else "nonpositive_candidates_share_all_gate_features"
        else:
            passed=sig[0] or sig[1]
            reason="no_distractors_with_same_id_history" if passed else "no_distractors_without_same_id_history"
            has_support=passed
        decisions.append({"item_id":item,"status":"explainable" if passed else "ambiguous","reason":reason,
            "equivalent_distractor_count":len(equivalent),"equivalent_distractor_witness_ids":equivalent[:5],
            "contrasting_distractors_per_signal":counts,
            "positive_supporting_distractors_per_signal":supporting,"positive_supporting_query_terms":supporting_terms,
            "has_any_positive_supporting_contrast":bool(has_support),"gate_features":{
                "history_click":sig[0],"history_purchase":sig[1],"history_brand_match":sig[2],
                "history_leaf_category_match":sig[3],"query_terms_present":sorted(sig[4])}})
    count=sum(d["status"]=="explainable" for d in decisions)
    status="explainable" if count==len(decisions) else "ambiguous"
    reason=("all_observed_positive_items_distinguishable" if status=="explainable" else
            "partially_distinguishable_observed_positive_items" if count else
            "no_observed_positive_item_distinguishable")
    return {"protocol":VERSION,"status":status,"reason":reason,"positive_count":len(positives),
        "negative_count":len(negatives),"explainable_positive_count":count,
        "positive_items":decisions,"signal_kinds":sorted(signals)}
