"""Task-focused shopping facts shared by runtime, supervision and teachers."""

from collections import Counter
from difflib import SequenceMatcher
import unicodedata


def normalized(value):
    return unicodedata.normalize("NFKC", str(value or "")).casefold().strip()


def known(value):
    return normalized(value) not in ("", "unknown", "无", "无品牌", "其他", "其他/other")


def query_match(left, right):
    """Compare complete queries; a shared two-character fragment is insufficient."""
    left, right = normalized(left), normalized(right)
    return bool(left and right and (left == right or
        min(len(left), len(right)) >= 3 and
        (left in right or right in left or SequenceMatcher(None, left, right).ratio() >= .7)))


def product_match(product, candidates):
    if product.get("item_id") is not None and any(product["item_id"] == p.get("item_id") for p in candidates):
        return 4
    best = 0
    for candidate in candidates:
        category = any(known(product.get(k)) and product.get(k) == candidate.get(k)
                       for k in ("category_level3_id", "category_level3_name"))
        brand = known(product.get("brand_name")) and normalized(product["brand_name"]) == normalized(candidate.get("brand_name"))
        best = max(best, 2 if category and brand else int(category))
    return best


def event_match(event, query, candidates):
    products = [p for key in ("clicked_items", "purchased_items") for p in event.get(key, [])]
    return max(3 if query_match(event.get("query"), query) else 0,
               max((product_match(p, candidates) for p in products), default=0))


def response_evidence(state):
    """Select recent facts and index differences without duplicating product records."""
    # Renderers also accept a display-only context with no search history.
    query, candidates = state.get("query", ""), state["displayed_items"]
    memory = state.setdefault("short_term_memory", {})
    recent = memory.get("search_history", [])
    # Keep the last two events as continuity, plus relevant recent events in time order.
    retained = [e for i, e in enumerate(recent)
                if i >= len(recent) - 2 or event_match(e, query, candidates) >= 2]
    if len(retained) < len(recent):
        # Keep the chronological topic/outcome path even when detailed item cards
        # are selected by relevance. Counts use complete events before projection.
        memory['query_trace'] = [dict(
            clock='settled_step' if 'settled_step' in event else 'observed_time_index',
            index=event['settled_step'] if 'settled_step' in event else event['time_index'],
            query=event.get('query', ''),
            clicked_count=len(event['clicked_items']) if 'clicked_items' in event else None,
            purchased_count=len(event['purchased_items']) if 'purchased_items' in event else None,
        ) for event in recent]
    memory["search_history"] = retained
    memory["history_selection"] = {"available_recent_events": len(recent),
        "shown_recent_events": len(retained), "policy": "same item, related query or brand/category plus last two events"}
    older = state.get("retrieved_context", {}).get("history", {}).get("segments", [])
    events = [(e, event_match(e, query, candidates) >= 2) for e in retained]
    events.extend((e, True) for segment in older for e in segment.get("records", []))
    for event, detailed in events:
        for field in ("clicked_items", "purchased_items"):
            if field not in event:
                continue
            products = event[field]
            relevant = [p for p in products if product_match(p, candidates)]
            shown = sorted(relevant, key=lambda p: -product_match(p, candidates))[:6] if relevant else products[:3]
            if len(shown) < len(products):
                event[field] = shown
                event['omitted_' + field] = len(products) - len(shown)
            if not detailed:
                # Continuity needs the topic and recorded choices, not unrelated offer cards.
                event[field] = [{key: value for key, value in p.items()
                                 if key == 'item_id' or key == 'category_level3_name'
                                 or key == 'item_title' and not known(p.get('category_level3_name'))}
                                for p in shown]
    if state.get("behavioral_summary"):
        state["behavioral_summary"] = response_background(state["behavioral_summary"], candidates)
    return state


def response_background(background, candidates):
    """Keep candidate evidence and a small related sample; fold the rest by category."""
    clicks = Counter(background.get("recent_clicked_item_ids", []))
    purchases = Counter(background.get("recent_purchased_item_ids", []))
    details = {p["item_id"]: p for p in background.get("item_details", [])}
    candidate_ids = {p["item_id"] for p in candidates}
    ids = list(dict.fromkeys([*clicks, *purchases]))
    related = [item for item in ids if item not in candidate_ids and product_match(details.get(item, {}), candidates)]
    related.sort(key=lambda item: -product_match(details[item], candidates))
    selected = candidate_ids | set(related[:6])
    items, categories = [], {}
    for item in ids:
        product = details.get(item, {"item_id": item})
        counts = {"click_occurrences": clicks[item], "purchase_occurrences": purchases[item]}
        if item in selected:
            items.append({**product, **counts})
        else:
            category = product.get("category_level3_name") or "unknown"
            group = categories.setdefault(category, dict(category=category, click_occurrences=0, purchase_occurrences=0))
            for key, value in counts.items():
                group[key] += value
    groups = sorted(categories.values(), key=lambda row: -(row["click_occurrences"] + row["purchase_occurrences"]))
    return {key: value for key, value in background.items()
            if key not in ("item_details", "recent_clicked_item_ids", "recent_purchased_item_ids")} | {
        "related_items": items,
        "other_activity": {"click_occurrences": sum(row["click_occurrences"] for row in groups),
                           "purchase_occurrences": sum(row["purchase_occurrences"] for row in groups),
                           "top_categories": groups[:5]},
        "scope": "Snapshot list occurrences, not quantities or additional events; other_activity excludes related_items.",
    }


def candidate_comparison(state):
    """Compare against the final displayed history, including shared batch history."""
    candidates = state["displayed_items"]
    events = state["short_term_memory"].get("search_history", []) + [
        e for segment in state.get("retrieved_context", {}).get("history", {}).get("segments", [])
        for e in segment.get("records", [])]
    background = state.get("behavioral_summary") or {}
    clicks = {p["item_id"]: p["click_occurrences"] for p in background.get("related_items", [])}
    buys = {p["item_id"]: p["purchase_occurrences"] for p in background.get("related_items", [])}
    history = {}
    for event in events:
        for key, action in (("clicked_items", "click"), ("purchased_items", "purchase")):
            for p in event.get(key, []):
                history.setdefault(p["item_id"], set()).add(action)
    common = {key: candidates[0][key] for key in ("brand_name", "category_level3_name", "seller_name")
              if candidates and known(candidates[0].get(key)) and
              all(p.get(key) == candidates[0][key] for p in candidates)}
    prices = [p["price_raw"] for p in candidates if p.get("price_raw") is not None]
    rows = []
    for p in candidates:
        item = p["item_id"]
        rows.append({"item_id": item,
            "price_rank": 1 + sum(v < p["price_raw"] for v in prices) if p.get("price_raw") is not None else None,
            "recorded_same_item_click": bool(clicks.get(item) or "click" in history.get(item, ())),
            "recorded_same_item_purchase": bool(buys.get(item) or "purchase" in history.get(item, ()))})
    state["candidate_comparison"] = {"common_attributes": common, "known_prices": len(prices),
        "items": rows, "scope": "Selected events and background snapshot; overlapping counts are not added. No match means not found in supplied evidence, not never occurred."}
    return state
