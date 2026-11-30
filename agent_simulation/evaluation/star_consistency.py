"""Prose/action and visible-evidence checks for opt-in STaR v3."""

import re
from decimal import Decimal
from agent_simulation.evaluation.evidence_assessment import narrative

VERSION = "star-curation-v3"


def availability(view, role):
    """Compact input-only reminder; zero is observed, never a missing field."""
    if role == "customer":
        prices = {str(c["item_id"]): c["price_raw"] for c in view["candidate_context"]}
        return {
            "candidate_price_raw": prices,
            "behavior_features": view.get("behavior_features", {}),
        }
    (product,) = view["owned_products"]
    quote, shop = product["quote"], product["shop"]
    market = product.get("market", {})
    return {
        "valid_quote_observations": quote["valid_quote_observation_count"],
        "shop_activity": {
            k: shop.get(k)
            for k in (
                "up_products",
                "down_products",
                "denominator_known_previous_quote",
            )
        },
        "quote_traffic": quote.get("traffic"),
        "item_market_exposures": market.get("exposure_records"),
        "item_market_clicks": market.get("click_records"),
    }


def instructions(view, role):
    from agent_simulation.evaluation.star_claims import instructions as previous
    import json

    text = previous(role).replace(
        "先写简短解释，再列实际使用的引用和claims，最后给action。",
        "先比较证据，再在evaluation（Seller为hypothesis）明确本次选择或信息不足，最后给出与正文一致的action。",
    )
    text = text.replace("uncertainty说明缺失证据。", "uncertainty说明现有证据不能支持的推断。")
    return text + (
        "\n一致性核对：正文的本次点击、购买商品ID（或不选）必须与action分别一致；"
        "备选和历史行为需明确标作备选、历史。Seller正文方向须与action相对最后报价一致。"
        "证据不能解释本次动作时直说不能解释，不能改写成另一动作。"
        "\n价格核对：直接复制price_raw数值，例如输入7900就写7900，不写79.00；不换单位。"
        "\n证据覆盖核对：以下是原输入已有事实的索引。0也是观测值。"
        "有记录但不足以确定偏好或方向，应写“已有记录不能确定…”，不能写未提供该记录。"
        "可以指出缺少成本、库存、未来反应等输入确实没有的信息。\n"
        + json.dumps(availability(view, role), ensure_ascii=False, separators=(",", ":"))
    )


def prices_in(value):
    values = set()
    if isinstance(value, dict):
        for key, child in value.items():
            if ("price_raw" in key or key in ("p25", "median", "p75")) and isinstance(
                child, (int, float)
            ):
                if child > 0:
                    values.add(Decimal(str(child)))
            values.update(prices_in(child))
    elif isinstance(value, list):
        for child in value:
            values.update(prices_in(child))
    return values


def text_flags(rationale, view, role, action):
    text = narrative(rationale)
    flags = set()
    # Only price-adjacent numbers: IDs, event counts and percentages are not prices.
    prices = prices_in(view)
    for found in re.finditer(r"(?:价格|报价|价为|价是|价)[（(：:\s]*(\d+(?:\.\d+)?)", text):
        number = Decimal(found.group(1))
        if number not in prices and any(
            number * scale in prices for scale in (100, Decimal(".01"))
        ):
            flags.add("price_raw_scaled")
    if role == "customer":
        comparison = view.get("candidate_comparison", [])
        same_class_click = any(
            c.get("history_matching_item_ids", {}).get("click_category3")
            or c.get("history_matching_item_ids", {}).get("click_category2")
            for c in comparison
        )
        if same_class_click and re.search(r"未见点击同类商品|没有点击过同类|无同类点击记录", text):
            flags.add("visible_category_history_claimed_missing")
        titles = {
            c["item_id"]: c["attributes"].get("item_title", "") for c in view["candidate_context"]
        }
        for match in re.finditer(
            r"(\d+)[^0-9。；\n]{0,70}?标题(?:中)?(?:未提(?:及)?|不含|没有)[‘'“\"]?([\u4e00-\u9fff]{2,8})",
            text,
        ):
            item, term = int(match.group(1)), match.group(2)
            if item in titles and term in titles[item]:
                flags.add("visible_title_term_claimed_missing")
        # Explicit final assertions only. Comparisons/historical/uncertain phrases are
        # deliberately not inferred by this conservative lexical check.
        conclusion = rationale.get("evaluation", "")
        for fragment in re.split(r"[。；;\n]", conclusion):
            if re.search(r"历史|曾|过去|备选|若|如果|无法|不确定|不足", fragment):
                continue
            for kind, word in (
                ("clicked_item_ids", "点击"),
                ("purchased_item_ids", "购买"),
            ):
                patterns = (
                    rf"(\d+)[^，。；]{{0,12}}(?:最可能被|更可能被|被|将被){word}",
                    rf"(?:倾向|决定|选择|预测|将|会){word}[：:\s]*(\d+)",
                )
                for pattern in patterns:
                    for match in re.finditer(pattern, fragment):
                        if int(match.group(1)) not in action[kind]:
                            flags.add("prose_action_mismatch")
                if re.search(rf"(?:不|不会|无需){word}", fragment) and action[kind]:
                    flags.add("prose_action_mismatch")
    else:
        (product,) = view["owned_products"]
        shop, quote = product["shop"], product["quote"]
        market = product.get("market", {})
        # Preserve scope: lack of cost/future reactions is legitimate.
        for sentence in re.split(r"[。；;\n]", text):
            missing = re.search(
                r"缺少|缺乏|未提供|没有.{0,3}(?:数据|记录)|无.{0,3}(?:数据|记录)",
                sentence,
            )
            if not missing or re.search(r"未来|成本|库存|利润|弹性|因果", sentence):
                continue
            if (
                re.search(r"同店|店铺活动", sentence)
                and (shop.get("denominator_known_previous_quote") or 0) > 0
            ):
                flags.add("visible_shop_evidence_claimed_missing")
            for word, key in (("曝光", "exposure_records"), ("点击", "click_records")):
                observed = market.get(key, {}).get("own_value") is not None
                traffic = quote.get("traffic") or {}
                observed |= traffic.get("exposures" if word == "曝光" else "clicks") is not None
                if word in sentence and observed:
                    flags.add("visible_traffic_evidence_claimed_missing")
        target_price = action["prices"][0]["price_raw"]
        previous = quote.get("last_valid_price_raw")
        hypothesis = rationale.get("hypothesis", "")
        # A unique decisive direction, not a comparison of alternatives.
        directions = [
            d
            for d, words in (
                (1, "上涨|上调|涨价"),
                (-1, "下跌|下调|降价"),
                (0, "维持|保持"),
            )
            if re.search(words, hypothesis)
        ]
        if (
            previous is not None
            and len(directions) == 1
            and not re.search(r"可能|或|不足|无法|缺乏|不确定", hypothesis)
        ):
            actual = (target_price > previous) - (target_price < previous)
            if actual != directions[0]:
                flags.add("prose_action_mismatch")
    return sorted(flags)
