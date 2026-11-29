"""Versioned readable Seller projections; canonical source blocks remain in a sidecar."""
from copy import deepcopy
import json
import re

from agent_simulation.data.common import require
from agent_simulation.data.history_records import has_observed_price
from agent_simulation.agents.context.seller_features import with_evidence_id

VERSION = "seller-readable-v1"


def mark_readable(context):
    require(context.get("context_protocol") == "seller-change-v1", "Readable Seller needs change protocol")
    result = deepcopy(context)
    result["seller_view_version"] = VERSION
    return with_evidence_id(result)


def _clean(value):
    excluded = {"evidence_id", "scope", "selection", "interpretation", "history_length_note",
                "history_cutoff_exclusive"}
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items() if k not in excluded}
    if isinstance(value, list):
        return [_clean(v) for v in value]
    return value


def quote_runs(rows):
    """Only consecutive observed equal quotes merge; unknown observations break runs."""
    runs = []
    for row in rows:
        observed = has_observed_price(row)
        price = row.get("price_raw") if observed else None
        if observed and runs and runs[-1]["price_raw"] == price:
            run = runs[-1]
            run["count"] += 1
            run["end_time_index"] = row["time_index"]
        else:
            run = {"price_raw": price, "count": 1, "start_time_index": row["time_index"],
                   "end_time_index": row["time_index"]}
            runs.append(run)
        nonzero = {k: row[k] for k in ("exposure_records", "click_records", "purchase_records")
                   if isinstance(row.get(k), (int, float)) and row[k] > 0}
        if nonzero:
            run.setdefault("nonzero_observations", []).append({"time_index": row["time_index"], **nonzero})
    return runs


def _alias(kind, item, count):
    return kind if count == 1 else f"{kind}:{item}"


def readable_view(context):
    validate_sources(context)
    products = context["owned_products"]
    result = {"profile": deepcopy(context.get("profile", {})),
              "decision_time_index": context["history_cutoff_exclusive"],
              "requested_price_item_ids": deepcopy(context["requested_price_item_ids"]),
              "owned_products": []}
    features = {p["item_id"]: p for p in context.get("behavior_features", {}).get("products", [])}
    for product in products:
        item = product["item_id"]
        own = {k: deepcopy(product[k]) for k in ("item_id", "item_title", "brand_name",
               "category_level1_name", "category_level2_name", "category_level3_name") if k in product}
        quote = product["quote_evidence"]
        q = {k: deepcopy(quote[k]) for k in (
            "history_observation_count", "valid_quote_observation_count", "first_observed_time_index",
            "last_observed_time_index", "last_valid_price_raw", "last_valid_quote_time_index",
            "prior_change_count", "observations_since_last_change", "last_change", "no_change_status") if k in quote}
        q["gap_since_last_observation"] = context["history_cutoff_exclusive"] - quote["last_observed_time_index"]
        q["quote_runs"] = quote_runs(quote.get("recent_quote_observations", []))
        # Keep unique historical descriptors, but remove the duplicate per-product feature block.
        unique = {k: deepcopy(v) for k, v in features.get(item, {}).items()
                  if k in ("median_price_raw", "observed_quote_change_fraction", "observed_upward_pairs",
                           "observed_downward_pairs", "median_absolute_relative_change")}
        if unique:
            q["historical_summary"] = unique
        traffic = quote.get("traffic_evidence")
        if traffic and traffic.get("exposures") is not None and traffic.get("status") != "insufficient":
            q["traffic"] = _clean(traffic)
        if product.get("business_summary"):
            q["business_snapshot"] = _clean(product["business_summary"])
        q["reference"] = _alias("quote", item, len(products))
        own["quote"] = q
        shop = product["same_shop_activity"]
        den = shop["denominator_known_previous_quote"]
        activity = {k: deepcopy(shop[k]) for k in ("window", "denominator_known_previous_quote",
                    "missing_previous_quote_products", "up_products", "down_products",
                    "earliest_previous_time_index", "latest_ending_time_index")}
        activity["summary"] = (f"窗口内末次报价且有前次报价的同店其他商品{den}件：上涨{shop['up_products']}件、下跌{shop['down_products']}件"
                               if den else "无可比较的同店商品报价对")
        activity["previous_quote_predates_window"] = bool(den and
            shop["earliest_previous_time_index"] < shop["window"]["start_inclusive"])
        activity["reference"] = _alias("shop", item, len(products))
        own["shop"] = activity
        market = product.get("market_position")
        if market and market.get("status") != "missing_category":
            own["market"] = {**_clean(market), "reference": _alias("market", item, len(products))}
        result["owned_products"].append(own)
    return result


def source_blocks(context):
    """Build independently identified visible blocks after canonical provenance validation."""
    view = readable_view(context)
    blocks = {}
    actor = context.get("evidence_actor_id", context.get("profile", {}).get("seller_id"))
    for product, visible in zip(context["owned_products"], view["owned_products"]):
        for name, key in (("quote", "quote_evidence"), ("shop", "same_shop_activity"), ("market", "market_position")):
            if name not in visible:
                continue
            value = deepcopy(visible[name])
            value.pop("reference", None)
            if name == "quote":
                value["product"] = {k: deepcopy(v) for k, v in visible.items() if k not in ("quote", "shop", "market")}
            blocks[visible[name]["reference"]] = with_evidence_id({
                "seller_id": actor, "item_id": product["item_id"],
                "history_cutoff_exclusive": context["history_cutoff_exclusive"],
                "source_evidence_id": product[key]["evidence_id"], "value": value})
    return blocks


def reference_map(context):
    """A quote alias cannot expose another item, omitted traffic, or market block."""
    return {alias: block["evidence_id"] for alias, block in source_blocks(context).items()}


def validate_sources(context):
    require(context.get("seller_view_version") == VERSION, "Unknown Seller view version")
    require(context.get("context_protocol") == "seller-change-v1", "Wrong Seller protocol")
    actor, cutoff = context.get("evidence_actor_id", context.get("profile", {}).get("seller_id")), context["history_cutoff_exclusive"]
    require(type(actor) is int and type(cutoff) is int, "Missing Seller source identity")
    require(context.get("evidence_id") == with_evidence_id(context)["evidence_id"], "Seller sidecar hash mismatch")
    for p in context["owned_products"]:
        require(p.get("seller_id", actor) == actor, "Seller product owner mismatch")
        q, s = p["quote_evidence"], p["same_shop_activity"]
        for block in (q, s):
            require(block.get("evidence_id") == with_evidence_id(block)["evidence_id"], "Seller block hash mismatch")
            require(block["seller_id"] == actor, "Seller source actor mismatch")
        require(q["item_id"] == p["item_id"] and s["excluded_item_id"] == p["item_id"], "Seller source item mismatch")
        require(q["history_cutoff_exclusive"] == cutoff, "Seller source cutoff mismatch")
        for key in ("first_observed_time_index", "last_observed_time_index", "last_valid_quote_time_index"):
            require(0 <= q[key] < cutoff, "Non-prior Seller quote")
        for row in q.get("recent_quote_observations", []):
            require(0 <= row["time_index"] < cutoff, "Non-prior Seller quote row")
        if q.get("last_change"):
            require(0 <= q["last_change"]["before_time_index"] < q["last_change"]["after_time_index"] < cutoff,
                    "Non-prior Seller change")
        require(0 <= s["window"]["start_inclusive"] < s["window"]["end_exclusive"] <= cutoff,
                "Non-prior Seller shop window")
        for key in ("earliest_previous_time_index", "latest_ending_time_index"):
            require(s.get(key) is None or 0 <= s[key] < cutoff, "Non-prior Seller shop quote")
        market = p.get("market_position", {})
        if market.get("window"):
            require(0 <= market["window"]["start_inclusive"] <= market["window"]["end_exclusive"] <= cutoff,
                    "Non-prior Seller market")
        for peer in market.get("competitor_examples", {}).get("products", []):
            require(peer["seller_id"] != actor and 0 <= peer["reference_price_time_index"] < cutoff,
                    "Own-shop or non-prior Seller market quote")
        if p.get("business_summary"):
            require(0 <= p["business_summary"]["observed_time_index"] < cutoff, "Non-prior Seller business snapshot")


def instructions(*, direct=False):
    text = """根据严格早于决策时间的观测，预测各指定商品下一次实际报价。价格保留原始数值，货币单位未确认；成本、利润和未观测信息均未知。
时间索引仅表示排序，差值不是日历时长。同价记录合并只表示这些观测报价相同，未观测区间未知；距变价的次数按有效报价观测计算。
逐条行为只列非零值，省略项不能推断为已知零。30天经营快照与报价事件可能重叠，不能相加；流量相关性不证明需求弹性或因果。
比较市场数据须核对商品规格、标题和报价时间；同类目不代表相同规格，市场分位数只适用于所列范围。"""
    if direct:
        return text + "\n仅输出action JSON中的报价动作。"
    return text + """
输出rationale和action JSON。rationale写一个简短hypothesis、一至两条evidence和一句uncertainty；区分不变价与支持变价的证据，不复述所有记录。
每条evidence用方括号引用可见reference，例如[quote]、[shop]、[market]；多商品使用实际显示的[quote:商品ID]等。
缺失块没有引用名。引用仅标识来源，不保证解释成立。"""


def check_readable_evidence(trajectory):
    from agent_simulation.evaluation.seller_quality import check_seller_evidence
    try:
        require(trajectory.get("seller_view_version") == VERSION, "Unknown Seller trajectory view version")
        context = trajectory["evidence_context"]
        view = readable_view(context)
        require(any(m.get("role") == "user" and json.loads(m["content"]) == view
                    for m in trajectory["messages"] if str(m.get("content", "")).startswith("{")),
                "Seller view differs from sidecar")
        rationale = trajectory["rationale"]
        final = trajectory["messages"][-1]
        require(final["role"] == "assistant" and json.loads(final["content"]) ==
                {"rationale": rationale, "action": trajectory["final_action"]}, "Seller original transcript mismatch")
        mapping = reference_map(context)
        mapped = deepcopy(rationale)
        for i, claim in enumerate(mapped.get("evidence", [])):
            if isinstance(claim, dict):
                require(set(claim) == {"reference", "statement"} and claim["reference"] in mapping
                        and isinstance(claim["statement"], str) and claim["statement"].strip(),
                        "Invalid structured Seller reference")
                require("[" not in claim["statement"] and "]" not in claim["statement"],
                        "Embedded Seller reference outside constrained field")
                mapped["evidence"][i] = "[" + mapping[claim["reference"]] + "] " + claim["statement"]
                continue
            refs = re.findall(r"\[([^\[\]]+)\]", claim)
            require(refs and all(ref in mapping for ref in refs), "Unknown Seller readable reference")
            mapped["evidence"][i] = re.sub(r"\[([^\[\]]+)\]", lambda m: "["+mapping[m[1]]+"]", claim)
        record = deepcopy(trajectory)
        record.pop("seller_view_version", None)
        record.pop("evidence_context", None)
        record.update(rationale=mapped, messages=[
            {"role": "user", "content": json.dumps(list(source_blocks(context).values()), ensure_ascii=False)},
            {"role": "assistant", "content": json.dumps({"rationale": mapped, "action": trajectory["final_action"]}, ensure_ascii=False)}])
        return check_seller_evidence(record)
    except (ValueError, KeyError, TypeError, IndexError) as exc:
        return {"accepted": False, "status": "failed", "reasons": ["invalid_seller_readable_evidence"], "detail": str(exc)}
