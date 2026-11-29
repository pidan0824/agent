"""Readable fixed Response views; canonical provenance stays outside model messages."""
from collections import Counter
from copy import deepcopy
import json

from agent_simulation.data.common import require

PROTOCOL = "readable-v1"
STAGES = ("A", "B", "C")
CUSTOMER_RULES = """
Use the supplied Customer observations. Raw prices retain their source numbers;
currency and unit are unconfirmed. Missing values are unknown, not zero.
time_index is an ordering clock, not a calendar duration.
历史快照与搜索事件有重叠，不要累计；未显示的历史可能还有其他行为。
候选共用店铺见 candidate_shop；商品单独标注的店铺为例外。
"""
HISTORY_PRODUCT_FIELDS = ("item_id", "item_title", "brand_name", "category_level2_name",
                          "category_level3_name", "seller_name", "price_raw")
BUDGETED_VIEW = "customer-v3"
PREVIOUS_BUDGETED_VIEW = "customer-v2"
COMPACT_EKB_VERSION = "ekb-compact-v1"
_MODEL_METADATA = {"snapshot_detail_selection", "history_scope", "background_history_scope",
                   "memory_status", "information_mode", "history_token_budget",
                   "context_protocol", "readable_stage", "readable_history_policy",
                   "readable_history_tokens", "evidence_actor_id", "history_cutoff_exclusive",
                   "available_history_events", "selected_history_events", "candidate_protocol"}


def customer_budget_view(view):
    """Presentation-only pruning; provenance and unabridged facts stay in the sidecar."""
    value = deepcopy(view)
    for key in _MODEL_METADATA:
        value.pop(key, None)
    features = value.get("behavior_features", {})
    for key in ("limitations", "schema", "historical_cutoff_exclusive"):
        features.pop(key, None)
    features.get("observed", {}).pop("clock", None)
    features.get("background_snapshot", {}).pop("interpretation", None)
    for event in value["history_events"]:
        for field in ("clicked_items", "purchased_items"):
            if field in event:
                event[field] = [{k: deepcopy(p[k]) for k in HISTORY_PRODUCT_FIELDS if k in p}
                                for p in event[field]]
    # Budgeted product lines supersede the raw ID sequences.
    snapshot = value.get("prior_interacted_products", {})
    for field in ("recent_clicked_item_ids", "recent_purchased_item_ids", "scope"):
        snapshot.pop(field, None)
    for product in snapshot.get("products", []):
        product.pop("seller_id", None)
    snapshot.get("folded", {}).pop("order", None)
    candidates = value["candidate_context"]
    shops = Counter((p["attributes"].get("seller_id"), p["attributes"].get("seller_name"))
                    for p in candidates if p["attributes"].get("seller_name"))
    if shops:
        (seller_id, seller_name), count = shops.most_common(1)[0]
        if type(seller_id) is int and seller_id > 0 and count >= 2 and count > len(candidates) / 2:
            value["candidate_shop"] = {"seller_id": seller_id, "seller_name": seller_name}
            for p in candidates:
                if (p["attributes"].get("seller_id"), p["attributes"].get("seller_name")) == (seller_id, seller_name):
                    p["attributes"].pop("seller_id", None)
                    p["attributes"].pop("seller_name", None)
    return value


def compact_budget_view(view):
    value = customer_budget_view(view)
    observed = value.get("behavior_features", {}).get("observed", {})
    value["behavior_features"] = {key: observed[key] for key in
        ("history_events", "requests_with_clicks", "requests_with_purchases") if key in observed}
    for p in value["candidate_context"]:
        attrs = p["attributes"]
        price = ({"price_raw": attrs.pop("price_raw"),
                  "time_index": p["historical_price_time_index"]}
                 if "price_raw" in attrs else "未知")
        order = ("item_title", "brand_name", "category_level2_name", "category_level3_name")
        p["attributes"] = {**{key: attrs[key] for key in order if key in attrs},
                           **{key: val for key, val in attrs.items() if key not in order}}
        p["historical_price"] = price
        for key in ("current_price_status", "historical_price_status", "historical_price_time_index"):
            p.pop(key, None)
    order = ("profile", "behavior_features", "history_events", "prior_interacted_products",
             "query", "candidate_shop", "candidate_context")
    return {key: value[key] for key in order if key in value}


def ekb_version(value):
    """Old saved sidecars and trajectories keep their original schema."""
    context = value.get("evidence_context", value)
    return COMPACT_EKB_VERSION if context.get("_readable_view_version") == BUDGETED_VIEW else "ekb-v1"


def readable_view(context):
    """Render stored facts directly, without hash joins in the model input."""
    from agent_simulation.evaluation.customer_evidence import expand_sources
    c = expand_sources(deepcopy(context))
    facts = c["facts"]
    exclude = {"facts", "history_events", "candidate_context", "context_protocol",
               "readable_stage", "readable_history_policy", "_folded_snapshot", "_readable_view_version", "_evidence_display", "_compact_prompt"}
    view = {k: deepcopy(v) for k, v in c.items() if k not in exclude}
    view.update(context_protocol=PROTOCOL, readable_stage=c["readable_stage"],
                readable_history_policy=c.get("readable_history_policy", "frozen"))
    events = []
    for row in c["history_events"]:
        event = {"event_id": row["event_id"].replace("history:", "event:", 1),
                 "time_index": row["time_index"]}
        for field, ref in row["fact_refs"].items():
            event[field] = deepcopy(facts[ref]["value"])
        events.append(event)
    view["history_events"] = events
    snapshot = next((f for f in facts.values() if f["kind"] == "background" and
                     f["field"] == "recent_item_ids"), None)
    if snapshot:
        snap = {"observed_time_index": snapshot["time_index"],
                "scope": "历史快照；与搜索事件重叠，不相加。次数仅限保留列表，缺少记录不等于从未交互。"}
        if view["readable_history_policy"] == "frozen":
            snap.update(deepcopy(snapshot["value"]))
        snap["products"] = [deepcopy(f["value"]) for f in facts.values()
                            if f["kind"] == "background" and f["field"] == "item_history"]
        if "_folded_snapshot" in c:
            snap["folded"] = deepcopy(c["_folded_snapshot"])
        view["prior_interacted_products"] = snap
    products = []
    for row in c["candidate_context"]:
        refs = row["fact_refs"]
        p = {"item_id": row["item_id"], "attributes": {
            field: deepcopy(facts[ref]["value"]) for field, ref in refs.items()},
            "current_price_status": row.get("current_price_status", "unknown"),
            "historical_price_status": row.get("historical_price_status", "unknown")}
        if "price_raw" in refs:
            p["historical_price_time_index"] = facts[refs["price_raw"]]["time_index"]
        else:
            p["historical_price"] = "未知"
        if c["readable_stage"] == "A":
            if "snapshot_interactions" in row:
                p["snapshot_interactions"] = {k: deepcopy(v) for k, v in
                    row["snapshot_interactions"].items() if k != "fact_ref"}
            p["related_history"] = []
            for link in row.get("related_history", []):
                f = facts[link["fact_ref"]]
                value = f["value"]
                historical = value if f["field"] == "item_history" else next(
                    item for item in value if item["item_id"] == link["item_id"])
                p["related_history"].append({
                    "item_id": link["item_id"], "item_title": historical.get("item_title"),
                    "source": ("snapshot" if f["kind"] == "background" else
                               f["source_id"].replace("history:", "event:", 1)),
                    "behavior_field": f["field"],
                    **{k: deepcopy(v) for k, v in link.items()
                       if k not in ("fact_ref", "item_id")}})
        products.append(p)
    view["candidate_context"] = products
    if c.get("_readable_view_version") == BUDGETED_VIEW:
        result = compact_budget_view(view)
        if c.get("_evidence_display"):
            from agent_simulation.evaluation.customer_display import evidence_table
            result["candidate_evidence"] = evidence_table(result)
        return result
    return customer_budget_view(view) if c.get("_readable_view_version") == PREVIOUS_BUDGETED_VIEW else view


def reference_map(context, view=None):
    """Readable references resolve only to facts that are actually visible."""
    view = view or readable_view(context)
    mapping = {}
    snapshot = view.get("prior_interacted_products", {})
    visible_ids = {p["item_id"] for p in snapshot.get("products", [])}
    for field in ("recent_clicked_item_ids", "recent_purchased_item_ids"):
        visible_ids.update(snapshot.get(field, []))
    visible_history_items = {}
    for event in view.get("history_events", []):
        source_id = event["event_id"].replace("event:", "history:", 1)
        for field in ("clicked_items", "purchased_items"):
            visible_history_items[(source_id, field)] = {
                item["item_id"] for item in event.get(field, [])}
    for ref, fact in context["facts"].items():
        kind, field = fact["kind"], fact["field"]
        aliases = []
        if kind == "query":
            aliases.append("query")
        elif kind == "history":
            aliases.append(fact["source_id"].replace("history:", "event:", 1))
            if field in ("clicked_items", "purchased_items"):
                visible = visible_history_items.get((fact["source_id"], field), set())
                aliases.extend("item:" + str(item["item_id"]) for item in fact["value"]
                               if item["item_id"] in visible)
        elif kind == "product":
            aliases.append("item:" + str(fact["item_id"]))
        elif kind == "background" and field == "item_history":
            aliases.append("item:" + str(fact["item_id"]))
        elif kind == "background" and field == "recent_item_ids":
            if view.get("readable_history_policy") == "frozen":
                aliases.append("snapshot")
            for ids in fact["value"].values():
                aliases.extend("item:" + str(i) for i in set(ids) & visible_ids)
        for alias in set(aliases):
            mapping.setdefault(alias, []).append(ref)
    return mapping


def validate_sources(context):
    """Validate every visible source, including uncited prices."""
    actor, cutoff = context["evidence_actor_id"], context["history_cutoff_exclusive"]
    for fact in context["facts"].values():
        if fact["kind"] in ("history", "background"):
            require(fact.get("actor_id") == actor, "Readable source actor mismatch")
            require(type(fact.get("time_index")) is int and
                    0 <= fact["time_index"] < cutoff, "Readable non-prior history")
        if fact["kind"] == "product" and fact["field"] == "price_raw":
            require(type(fact.get("time_index")) is int and
                    0 <= fact["time_index"] < cutoff, "Readable price needs a strictly-prior timestamp")


def mark_readable(context, stage="A", policy="frozen"):
    require(stage in STAGES and policy in ("frozen", "budgeted"), "Unknown readable stage or history policy")
    result = deepcopy(context)
    result.update(context_protocol=PROTOCOL, readable_stage=stage, readable_history_policy=policy)
    if policy == "budgeted":
        result["_readable_view_version"] = BUDGETED_VIEW
    validate_sources(result)
    return result


def semantic_values(context):
    """Inventory for the independent A-view comparison (values, not transport IDs)."""
    return {(f["kind"], f["source_id"], f["field"]): f["value"]
            for f in context["facts"].values()}


def view_values(view):
    result = {}
    if "query" in view:
        result[("query", "current_query", "query")] = view["query"]
    for event in view["history_events"]:
        for field in ("query", "clicked_items", "purchased_items"):
            if field in event:
                result[("history", event["event_id"].replace("event:", "history:", 1), field)] = event[field]
    for p in view["candidate_context"]:
        for field, value in p["attributes"].items():
            result[("product", "item:" + str(p["item_id"]), field)] = value
    snapshot = view.get("prior_interacted_products")
    if snapshot:
        source = f'background:{view["evidence_actor_id"]}:{snapshot["observed_time_index"]}'
        lists = {f: snapshot[f] for f in ("recent_clicked_item_ids", "recent_purchased_item_ids") if f in snapshot}
        result[("background", source, "recent_item_ids")] = lists
        for p in snapshot["products"]:
            result[("background", source + ":item:" + str(p["item_id"]), "item_history")] = p
    return result


def budget_readable(context, *, tokenizer, budget, event_limit=10):
    """Fit whole events/products with exact serialized history tokens; never use labels."""
    require(type(budget) is int and budget >= 0, "Invalid readable history budget")
    full = mark_readable(context, context["readable_stage"], "budgeted")
    facts = full["facts"]
    snapshots = [f for f in facts.values() if f["kind"] == "background" and f["field"] == "recent_item_ids"]
    lists = snapshots[0]["value"] if snapshots else {}
    # Snapshot sequences have no individual timestamps. Preserve source sequence order;
    # do not claim it is independently verified event recency.
    ids = list(dict.fromkeys(lists.get("recent_clicked_item_ids", []) +
                             lists.get("recent_purchased_item_ids", [])))
    candidates = {p["item_id"] for p in full["candidate_context"]}
    details = {f["item_id"]: ref for ref, f in facts.items()
               if f["kind"] == "background" and f["field"] == "item_history"}
    ordered = sorted(details, key=lambda i: (i not in candidates, ids.index(i) if i in ids else len(ids), i))
    event_ids = [e["event_id"] for e in sorted(full["history_events"],
                  key=lambda e: (e["time_index"], e["event_id"]), reverse=True)][:event_limit]
    if full.get("_evidence_display"):
        from agent_simulation.evaluation.customer_display import relevance
        from agent_simulation.evaluation.customer_context import history_relevance
        raw_candidates=[{"item_id":p["item_id"], **{k:facts[v]["value"] for k,v in p["fact_refs"].items()}}
                        for p in full["candidate_context"]]
        query=full.get("query","")
        ordered=[i for i in ordered if relevance(facts[details[i]]["value"],raw_candidates,query)]
        ordered.sort(key=lambda i:(-relevance(facts[details[i]]["value"],raw_candidates,query),
                                   ids.index(i) if i in ids else len(ids),i))
        score=history_relevance({"displayed_items":raw_candidates,"query":query})
        event_scores={}
        for e in full["history_events"]:
            event={k:facts[v]["value"] for k,v in e["fact_refs"].items()}
            s=score(event)
            event_scores[e["event_id"]]=(s.same_item,s.same_query,s.lexical,s.category)
        recent=event_ids[:2]
        selected=[e for e in full["history_events"] if any(event_scores[e["event_id"]]) or e["event_id"] in recent]
        selected.sort(key=lambda e:(event_scores[e["event_id"]],e["time_index"]),reverse=True)
        event_ids=[e["event_id"] for e in selected[:event_limit]]
    def render(chosen_events, chosen_items):
        c = deepcopy(full)
        c["facts"] = {ref: f for ref, f in facts.items()
                      if f["kind"] != "history" and
                      not (f["kind"] == "background" and f["field"] == "item_history")}
        c["facts"].update({ref: f for ref, f in facts.items()
                          if f["kind"] == "history" and f["source_id"] in chosen_events})
        c["facts"].update({details[i]: facts[details[i]] for i in chosen_items})
        c["history_events"] = [e for e in full["history_events"] if e["event_id"] in chosen_events]
        # Rebuild only links to the selected visible history.
        from agent_simulation.evaluation.customer_background import candidate_links
        candidate_links(c)
        omitted = [i for i in ids if i not in chosen_items]
        cats = Counter(facts[details[i]]["value"].get("category_level2_name", "未知")
                       if i in details else "未知" for i in omitted)
        c["_folded_snapshot"] = {"omitted_products": len(omitted), "categories": dict(sorted(cats.items())),
                                "order": "原始快照序列，无逐商品时间"}
        c["selected_history_events"] = len(c["history_events"])
        if "snapshot_detail_selection" in c:
            c["snapshot_detail_selection"] = {"available": len(details), "shown": len(chosen_items)}
        return c
    def cost(c):
        v = readable_view(c)
        fields = {key: v[key] for key in ("history_events", "prior_interacted_products") if key in v}
        return len(tokenizer.encode(json.dumps(fields, ensure_ascii=False, separators=(",", ":")),
                                    add_special_tokens=False))
    selected_events, selected_items = [], []
    value = render([], [])
    require(cost(value) <= budget, "Readable history budget cannot hold empty history metadata")
    # Candidate same-ID history is selected uniformly, never by target label or count.
    units = [("item", i) for i in ordered if i in candidates]
    units += [("event", e) for e in event_ids]
    units += [("item", i) for i in ordered if i not in candidates]
    for kind, ident in units:
        es = selected_events + [ident] if kind == "event" else selected_events
        its = selected_items + [ident] if kind == "item" else selected_items
        proposed = render(es, its)
        if cost(proposed) <= budget:
            value, selected_events, selected_items = proposed, es, its
    value["readable_history_tokens"] = cost(value)
    return value


def instructions(stage, *, concise=True):
    from agent_simulation.agents.prompts.customer_ekb import concise_ekb_instructions, ekb_instructions
    from agent_simulation.evaluation.customer_evidence import EVIDENCE_NOTE
    text = (concise_ekb_instructions() if concise else ekb_instructions()).replace(EVIDENCE_NOTE, "")
    text = text.replace("Cite the\nsupporting facts;", "Cite the supporting visible references;")
    text = text.replace("Write the explanation first, then evidence_refs: each preference\ncomparison needs both the historical B/H facts and the candidate P attribute IDs.",
                        "Write the explanation first, then cite the supporting visible references in evidence_refs.")
    if stage == "C":
        text = text.replace("Past interaction counts indicate familiarity, not a rule to choose the most\nfrequent item.",
            "同一商品的历史点击和购买是重要依据，需结合当前查询和候选之间的差异判断；历史交互不等于本次一定点击。")
    return text + """
价格未知的商品不能参与价格高低比较，但仍然可以被选择。历史价格不代表当前报价。
历史记录可支持推断，不能机械地选次数最多的商品；不要把短列表构造当作行为规则。
evidence_refs use only visible readable IDs: query, event:<event_id number>,
item:<item_id>, or snapshot when the full snapshot lists are shown.
Cite events for historical searches/actions and item IDs for supplied product attributes
or snapshot interactions. A citation establishes source availability, not a true preference.
"""


def readable_check(trajectory):
    """Bind the sidecar to the actual view, map aliases, then reuse legacy provenance checks."""
    from agent_simulation.evaluation.customer_evidence import check_evidence
    from agent_simulation.agents.schemas import strict_json
    try:
        context = trajectory["evidence_context"]
        require(context.get("context_protocol") == PROTOCOL, "Missing readable sidecar")
        validate_sources(context)
        view = readable_view(context)
        require(any(m.get("role") == "user" and strict_json(m["content"]) == view
                    for m in trajectory["messages"] if str(m.get("content", "")).startswith("{")),
                "Readable transcript differs from source sidecar")
        final = trajectory["messages"][-1]
        value = strict_json(final["content"])
        require(final["role"] == "assistant" and value.get("rationale") == trajectory["rationale"] and
                value.get("action") == trajectory["final_action"], "Readable original transcript mismatch")
        from agent_simulation.agents.schemas import validate_arguments
        from agent_simulation.evaluation.customer_evidence import EVIDENCE_SCHEMA
        if ekb_version(context) == COMPACT_EKB_VERSION:
            from agent_simulation.agents.prompts.customer_ekb import COMPACT_EKB_SCHEMA
            schema = deepcopy(COMPACT_EKB_SCHEMA)
            if (trajectory.get("generation_mode") == "answer_conditioned" and
                    trajectory.get("rationale_protocol") == "evidence-assessment-v1"):
                from agent_simulation.evaluation.evidence_assessment import claims_schema
                schema["properties"]["claims"] = claims_schema(view, "customer")
                schema["required"] = schema["required"] + ["claims"]
            validate_arguments(trajectory["rationale"], schema)
        validate_arguments(trajectory["rationale"]["evidence_refs"], EVIDENCE_SCHEMA)
        mapping = reference_map(context, view)
        mapped = deepcopy(trajectory["rationale"])
        for stage, refs in mapped["evidence_refs"].items():
            require(len(set(refs)) == len(refs), "Duplicate readable references")
            require(all(ref in mapping for ref in refs), "Unknown readable evidence reference")
            mapped["evidence_refs"][stage] = list(dict.fromkeys(x for ref in refs for x in mapping[ref]))
        canonical = deepcopy(context)
        for field in ("context_protocol", "readable_stage", "readable_history_policy"):
            canonical.pop(field, None)
        record = {k: deepcopy(v) for k, v in trajectory.items()
                  if k not in ("context_protocol", "evidence_context")}
        record.update(rationale=mapped, messages=[
            {"role": "user", "content": json.dumps(canonical, ensure_ascii=False)},
            {"role": "assistant", "content": json.dumps({"rationale": mapped,
                "action": trajectory["final_action"]}, ensure_ascii=False)}])
        return check_evidence(record)
    except (ValueError, KeyError, TypeError, StopIteration) as exc:
        return {"accepted": False, "status": "failed", "reasons": ["invalid_readable_evidence"],
                "detail": str(exc)}


def compact_instructions(stage, *, direct=False, single=False):
    """Budgeted v3 wording; frozen/v2 instructions remain reproducible."""
    data = """数据说明
价格保留来源原值，货币和单位未确认；缺失表示未知，不是零。time_index只表示先后顺序，不是日历时长。
历史快照与搜索事件可能重叠，不要把次数相加；次数只限保留列表，未显示的历史可能还有其他行为。
历史价格不代表当前报价，也不证明用户当时见过该价格；只使用对应商品自己的价格，未知价不能参与高低比较，但商品仍可选择。
候选的共同店铺见candidate_shop，单独标注的店铺为例外；标题相同的不同item_id不能互换。

任务
根据给定事实预测本次记录的点击和购买，两者是待预测动作；相关不等于点击，点击和购买分开判断，购买不必伴随记录的点击，两者都可为空。
"""
    choice = ("点击和购买合计最多选择一个不同的候选商品。" if single else
              "点击和购买的商品ID必须来自本次候选。")
    if direct:
        return data + choice + "\n\n输出\n仅输出动作JSON：clicked_item_ids和purchased_item_ids，不附解释。"
    counts = ("同一商品的历史点击和购买是重要依据，需结合当前查询和候选之间的差异判断；历史交互不等于本次一定点击。"
              if stage == "C" else "历史交互次数表示熟悉程度，不构成选择次数最多商品的规则。")
    return data + choice + "\n\n解释要求\n" + counts + """
用中文简短解释，保留原查询、商品措辞和ID。解释是可能的行为解释，不是用户真实想法；可提出相关动机假设，但不能替代偏好与属性的比较，不能编造商品属性、交互或当前价格。
stimulus用一句写本次具体需求，结合查询和能说明需求的历史事件；knowledge用一至两句说明具体候选ID与历史条目哪些属性一致或不同。
evaluation先比较选中项与最强备选，说明哪项差异与用户需求有关，再分别用一句给出点击判断和购买判断；不罗列全部候选，所有候选共有的类目不构成选某件的理由。
仅有一个候选时不要编造备选；证据无法区分候选时说明不确定性，不编造差异。不确定不自动意味着无动作，历史未购买也不意味着本次不购买。

输出与引用
仅输出JSON，先rationale后action。rationale仅包含stimulus、knowledge、evaluation、evidence_refs，不输出factors或style。
evidence_refs保留stimulus、knowledge、evaluation三个数组，只引用可见的query、event:<事件编号>、item:<商品ID>；query是字面量，不附搜索词。
历史搜索和行为引用event，商品属性或快照交互引用item；先写解释再给支持该解释的引用。引用只证明来源可用，不证明偏好推断成立。
"""
