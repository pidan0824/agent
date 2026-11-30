"""Finite, input-owned claim keys and supervision leakage checks for STaR v2."""

import re
from agent_simulation.data.common import require
from agent_simulation.evaluation.evidence_assessment import (
    history_index,
    known,
    normalized,
    query_terms,
    narrative,
)


def claim_catalog(view, role):
    """Each allowed key maps to exactly one true, visible fact; no targets."""
    result = {}
    if role == "seller":
        (product,) = view["owned_products"]
        n = product["quote"]["valid_quote_observation_count"]
        result[f"observation_count:{n}"] = {"type": "observation_count", "n": n}
        shop = product["shop"]
        up, down, den = (
            shop[k]
            for k in (
                "up_products",
                "down_products",
                "denominator_known_previous_quote",
            )
        )
        result[f"shop_change:{up}:{down}:{den}"] = {
            "type": "shop_change",
            "up": up,
            "down": down,
            "denominator": den,
        }
        return result
    for item, past in sorted(history_index(view).items()):
        for action in ("click", "purchase"):
            if past[action]:
                result[f"history_{action}:{item}"] = {
                    "type": "history_action",
                    "item_id": item,
                    "action": action,
                }
    query = query_terms(view["query"])
    titles = [normalized(c["attributes"].get("item_title", "")) for c in view["candidate_context"]]
    contrast = [t for t in query if any(t in title for title in titles)]
    contrast = [t for t in contrast if not any(t != other and t in other for other in contrast)]
    # Maximal query phrases, exact displayed attributes that occur in the title,
    # and the full title. Do not enumerate every possible substring.
    for candidate in view["candidate_context"]:
        item = candidate["item_id"]
        attrs = candidate["attributes"]
        title = normalized(attrs.get("item_title", ""))
        matches = [t for t in query if t in title]
        terms = {t for t in matches if not any(t != other and t in other for other in matches)}
        terms.update(
            normalized(attrs[k])
            for k in ("brand_name", "category_level2_name", "category_level3_name")
            if known(attrs.get(k)) and normalized(attrs[k]) in title
        )
        if 0 < len(title) <= 64:
            terms.add(title)
        for term in sorted(terms):
            result[f"title_has:{item}:{term}"] = {
                "type": "candidate_title_has",
                "item_id": item,
                "term": term,
            }
        for term in contrast:
            if term not in title:
                result[f"title_lacks:{item}:{term}"] = {
                    "type": "candidate_title_lacks",
                    "item_id": item,
                    "term": term,
                }
    return result


def claim_map_schema(view, role):
    return {
        "type": "object",
        "properties": {
            key: {"type": "boolean", "const": True} for key in claim_catalog(view, role)
        },
        "required": [],
        "additionalProperties": False,
    }


def expanded_claims(selected, view, role):
    require(isinstance(selected, dict), "v2 claims must be a fact-key object")
    catalog = claim_catalog(view, role)
    require(
        set(selected) <= set(catalog) and all(value is True for value in selected.values()),
        "Unknown claim key or non-true fact marker",
    )
    return [catalog[key] for key in selected]


LEAK_PATTERNS = {
    "private_generation_instruction": r"教师私有|教师身份|非教师用户|教师相关|动作条件|给定(?:的)?(?:动作|行为|答案)|指定(?:的)?(?:动作|行为|答案)|解释任务|写作约束|本条说明|收到的说明|输出约束|外部给定|teacher[\s_-]*(?:only|private|identity|instruction)|(?:given|provided|specified)[\s_-]*(?:action|answer|label)|conditioning[\s_-]*instruction|(?:当前|本次)(?:请求|要求|指定|给定)(?:的)?(?:报价|价格|动作|行为)|(?:requested|required)[\s_-]*(?:price|quote|action)",
}


def leakage_hits(rationale):
    text = narrative(rationale)
    return [name for name, pattern in LEAK_PATTERNS.items() if re.search(pattern, text, re.I)]


def instructions(role):
    task = (
        "模拟当前消费者，根据查询、候选和历史预测点击与购买。"
        "stimulus用一句说明需求，knowledge用一两句比较具体候选，evaluation用一句分别判断点击和购买。"
        if role == "customer"
        else "模拟当前商家，根据quote/shop/market评估下一次报价。"
        "hypothesis简述判断，evidence只列支持或反对依据，uncertainty说明缺失证据。"
    )
    keys = (
        "history_click:<商品ID> / history_purchase:<商品ID>仅表示过去行为；"
        "title_has/title_lacks:<商品ID>:<片段>表示标题逐字包含/不含该片段，不能代指价格、店铺或类目字段。"
        if role == "customer"
        else "observation_count:<N>是本商品有效报价观测总数；"
        "shop_change:<涨数>:<跌数>:<分母>是同店可比商品活动。"
    )
    return (
        task
        + """
1. 先写简短解释，再列实际使用的引用和claims，最后给action。claims是事实键到true的对象，可为空；未用的省略，不重复，不罗列输入。
2. 只使用可见事实；价格保留原值，不写“元”；缺失为未知，历史事件与快照次数不相加，折叠记录不等于没有历史行为。
"""
        + (
            "3. 将具体候选属性与查询或历史对应，比较最强备选；共有类目本身不能区分候选。\n"
            "4. 点击、购买分别判断，可无动作或仅购买；合计最多选一个商品。\n"
            if role == "customer"
            else "3. 比较维持、上涨、下跌的依据；同店活动是弱信号，不证明本品方向或幅度。\n"
            "4. 观测次数与同店分母分开核对；单次记录不能说明持续状态。\n"
        )
        + (
            "5. 证据不足直接说明，不用待解释行为反推偏好或调价原因，不提生成过程。\n"
            "claims键含义：" + keys
        )
    )


def conditioned_appendix(target_text, role):
    subject = "原消费者在原查询下的候选选择" if role == "customer" else "原商家的报价变化"
    return (
        "请依据前一条事实，对以下行为给出可能的证据解释，action须原样输出此JSON："
        + target_text
        + "。你仍在分析"
        + subject
        + "。这条补充只是输出约束，不是用户身份、历史事实或选择依据。"
        "只从原上下文寻找支持和反对证据；解释不了就说明不足。"
        "正文不提本说明、外部给定行为或生成过程。"
    )
