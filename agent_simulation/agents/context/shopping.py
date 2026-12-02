"""Select the Customer's visible shopping history and displayed product details."""

from copy import deepcopy

from agent_simulation.data.common import require
from agent_simulation.data.history_records import customer_history_limit
from agent_simulation.data.market.products import PROFILE_FIELDS
from agent_simulation.agents.retrieval.history import DEFAULT_HISTORY_ENCODER, prepare_customer_history


PRODUCT_FIELDS = (*PROFILE_FIELDS, "price_raw")


def recent_search_statistics(history):
    """Summarize completed searches in the retained window, separately for each clock."""
    by_source = {}
    for event in history:
        clicks = event.get("clicked_items")
        purchases = event.get("purchased_items")
        if clicks is None or purchases is None:
            continue
        source = "settled" if "settled_step" in event else "observed"
        by_source.setdefault(source, []).append((len(clicks), len(purchases)))

    result = {}
    for source, counts in by_source.items():
        requests = len(counts)
        clicked = sum(c > 0 for c, _ in counts)
        bought = sum(p > 0 for _, p in counts)
        result[source] = {
            "requests_with_recorded_outcomes": requests,
            "mean_clicked_items_per_request": round(sum(c for c, _ in counts) / requests, 4),
            "mean_purchased_items_per_request": round(sum(p for _, p in counts) / requests, 4),
            "requests_with_clicks": clicked,
            "requests_with_purchases": bought,
            "requests_without_click_or_purchase": sum(c == p == 0 for c, p in counts),
        }
    return result


def context(
    profile,
    observed,
    simulated=(),
    long_term=(),
    limit=None,
    *,
    cutoff,
    history_query="",
    history_products=(),
    history_embedder=DEFAULT_HISTORY_ENCODER,
    simulation_before=None,
    prepared_history=None,
    behavioral_summary=None,
):
    """Assemble recent and retrieved history from the same authorized snapshot."""
    n = customer_history_limit() if limit is None else limit
    pool = prepare_customer_history(
        observed, simulated, cutoff=cutoff, recent_n=n, user_id=profile.get("user_id"),
        simulation_before=simulation_before, prepared=prepared_history,
    )
    if behavioral_summary is not None:
        require(behavioral_summary["observed_time_index"] < cutoff, "Future Customer background")
    history = pool.recent_history()
    memory = {"search_history": history}
    if stats := recent_search_statistics(history):
        memory["recent_search_statistics"] = stats
    return {
        "profile": deepcopy(profile),
        "behavioral_summary": deepcopy(behavioral_summary),
        "history_cutoff_exclusive": cutoff,
        "short_term_memory": memory,
        "long_term_memory": deepcopy(list(long_term)),
        "retrieved_context": {"history": pool.retrieve(
            history_query, products=history_products, embedder=history_embedder, diagnostics=False)},
    }


def model_product(product):
    """Expose the displayed quote and an available reason when its price is unknown."""
    result = {key: product[key] for key in PRODUCT_FIELDS if key in product}
    if product.get("price_raw") is None and product.get("price_status") not in (None, "observed"):
        result["price_status"] = product["price_status"]
    return result


def shopping_history_event(event):
    """Expose only the product snapshots the Customer could see at decision time."""
    result = {
        k: deepcopy(v) for k, v in event.items() if k not in ("clicked_items", "purchased_items")
    }
    for field in ("clicked_items", "purchased_items"):
        if field in event:
            result[field] = [model_product(product) for product in event[field]]
    return result


def displayed_details(displayed, item_ids):
    requested = set(item_ids)
    require(requested and len(item_ids) == len(requested), "Empty or duplicate product query")
    by_id = {product["item_id"]: product for product in displayed}
    if not requested <= by_id.keys():
        raise PermissionError("Product is outside the current displayed candidate batch")
    return {"products": [model_product(by_id[item]) for item in item_ids]}


def project_customer(state, *, query=False):
    """Keep event boundaries and clocks while omitting internal search metadata."""
    require(isinstance(state, dict), "Customer context must be an object")
    profile = state.get("profile", {})
    require(isinstance(profile, dict), "Customer profile must be an object")
    owner = profile.get("user_id")

    def events(records):
        require(isinstance(records, list), "Customer history records must be a list")
        result = []
        for event in records:
            require(isinstance(event, dict), "Customer history record must be an object")
            # Catalog events are already owner-scoped and may omit the user ID.
            if "user_id" in event:
                require(event["user_id"] == owner, "Foreign Customer event")
            visible_event = dict(event)
            for key in ("user_id", "session_id", "request_id"):
                visible_event.pop(key, None)
            result.append(visible_event)
        return result

    visible = deepcopy(state)
    if "profile" in state:
        visible["profile"] = {key: value for key, value in profile.items() if key != "user_id"}
    if "candidate_batch" in state:
        # Batch numbers are bookkeeping and must not change the model's input size.
        visible["candidate_batch"] = {"request_item_count": state["candidate_batch"]["request_item_count"]}
    background = state.get("behavioral_summary")
    if background is not None:
        fields = ("item_id", "item_title", "brand_name", "category_level3_name")
        visible["behavioral_summary"] = {
            **background,
            "item_details": [
                {key: item[key] for key in fields if key in item}
                for item in background["item_details"]
            ],
        }
    if query and background is not None:
        # Query needs background interests; full titles remain in facts and the Response view.
        for item in visible["behavioral_summary"]["item_details"]:
            if item.get("category_level3_name") not in (None, "", "UNKNOWN"):
                item["item_title"] = None
    displayed = visible.get("displayed_items", ())
    if any("price_provenance" in item for item in displayed):
        visible["displayed_items"] = [
            {key: value for key, value in item.items() if key != "price_provenance"}
            for item in displayed
        ]
    memory = state.get("short_term_memory", {})
    require(isinstance(memory, dict), "Customer short-term memory must be an object")
    if "search_history" in memory:
        visible["short_term_memory"] = {**memory, "search_history": events(memory["search_history"])}

    retrieved = state.get("retrieved_context", {})
    require(isinstance(retrieved, dict), "Customer retrieved context must be an object")
    if "history" in retrieved:
        history = retrieved["history"]
        require(isinstance(history, dict), "Retrieved Customer history must be an object")
        segments = history.get("segments")
        require(isinstance(segments, list), "Retrieved Customer segments must be a list")
        selected = []
        for segment in segments:
            require(isinstance(segment, dict), "Retrieved Customer segment must be an object")
            if "owner_id" in segment:
                require(segment["owner_id"] == owner, "Foreign retrieved Customer history")
            require("records" in segment, "Retrieved Customer segment has no records")
            # The record carries time_index or settled_step, and the segment keeps its clock.
            visible_segment = {**segment, "records": events(segment["records"])}
            for key in ("owner_id", "start_inclusive", "end_inclusive"):
                visible_segment.pop(key, None)
            selected.append(visible_segment)
        visible_history = {**history, "segments": selected}
        for key in ("eligible_segments", "returned_segments"):
            visible_history.pop(key, None)
        visible["retrieved_context"] = {**retrieved, "history": visible_history}
    if "long_term_memory" in state:
        visible["long_term_memory"] = [
            {key: value for key, value in memory.items()
             if key not in ("memory_id", "owner", "source_ids")}
            for memory in state["long_term_memory"]
        ]
    if not query and "displayed_items" in visible:
        from agent_simulation.agents.context.customer_evidence import response_evidence
        response_evidence(visible)
    return visible
