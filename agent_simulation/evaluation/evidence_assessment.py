"""Opt-in evidence-assessment CoT: input-only gating and verifiable claims."""
from copy import deepcopy
import itertools
import json
import re
import unicodedata

from agent_simulation.agents.schemas import validate_arguments
from agent_simulation.data.common import require

VERSION = "evidence-assessment-v1"
UNKNOWN = {"", "unknown", "none", "null", "无", "无品牌", "其他", "其他/other"}
RESULT_PATTERNS = {
    "supervision_word": r"真实|标签|答案|已知结果|ground[\s_-]*truth|gold[\s_-]*(?:label|action|answer)",
    "action_condition": r"当前动作|动作设定|设定的|目标价|指定动作",
    "outcome_as_evidence": r"(?:被点击|被购买|被选择|仍被|点击和购买|点击并购买|购买了|点击了)[^。！？\n]{0,90}(?:说明|表明|反映)",
    "unconfirmed_currency": r"元",
}
LONG_TERM = re.compile(r"长期|一直|始终")
QUOTED = r"[‘'“\"]([^’'”\"]{1,40})[’'”\"]"


def normalized(value):
    return unicodedata.normalize("NFKC", str(value)).casefold().strip()


def known(value):
    return value is not None and normalized(value) not in UNKNOWN


def visible_input(request):
    values = []
    for message in request["messages"]:
        if message["role"] != "user":
            continue
        try:
            value = json.loads(message.get("content", ""))
        except (ValueError, TypeError):
            continue
        if isinstance(value, dict) and ("candidate_context" in value or "owned_products" in value):
            values.append(value)
    require(len(values) == 1, "Expected one frozen readable input")
    return values[0]


def history_index(view):
    """Presence only: never add snapshot counts to overlapping event counts."""
    result = {}
    def add(item, click=False, purchase=False):
        key = item["item_id"]
        record = result.setdefault(key, {"click": False, "purchase": False, "attributes": []})
        record["click"] |= bool(click)
        record["purchase"] |= bool(purchase)
        record["attributes"].append(item)
    for event in view.get("history_events", []):
        for item in event.get("clicked_items", []):
            add(item, click=True)
        for item in event.get("purchased_items", []):
            add(item, purchase=True)
    for item in view.get("prior_interacted_products", {}).get("products", []):
        add(item, click=item.get("click_occurrences", 0) > 0,
            purchase=item.get("purchase_occurrences", 0) > 0)
    return result


def query_terms(query):
    """Deterministic lexical heuristic; not a semantic relevance model."""
    terms = set()
    for token in re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]+", normalized(query)):
        if len(token) < 2:
            continue
        terms.add(token)
        if re.fullmatch(r"[\u4e00-\u9fff]+", token):
            for size in range(2, min(len(token), 4) + 1):
                terms.update(token[i:i+size] for i in range(len(token)-size+1))
    return sorted(terms, key=lambda t: (-len(t), t))


def pair_signals(left, right, view, index):
    la, ra = left["attributes"], right["attributes"]
    signals = []
    def signal(kind, lv, rv, value=None):
        if bool(lv) != bool(rv):
            signals.append({"kind": kind, "supports_item_id": left["item_id"] if lv else right["item_id"],
                            "other_item_id": right["item_id"] if lv else left["item_id"], "value": value})
    for action in ("click", "purchase"):
        signal("same_id_history_" + action, index.get(left["item_id"], {}).get(action, False),
               index.get(right["item_id"], {}).get(action, False))
    lt, rt = normalized(la.get("item_title", "")), normalized(ra.get("item_title", ""))
    exclusive = [term for term in query_terms(view.get("query", "")) if (term in lt) != (term in rt)]
    # Prefer maximal phrases so overlapping ngrams do not inflate the signal count.
    maximal = [t for t in exclusive if not any(t != other and t in other for other in exclusive)]
    for term in maximal:
        signal("exclusive_query_term", term in lt, term in rt, term)
    for field in ("brand_name", "category_level3_name"):
        past = {normalized(a[field]) for h in index.values() if h["click"] or h["purchase"]
                for a in h["attributes"] if known(a.get(field))}
        lv, rv = normalized(la.get(field, "")), normalized(ra.get(field, ""))
        signal("exclusive_history_" + field, known(la.get(field)) and lv in past,
               known(ra.get(field)) and rv in past)
    return signals


def scene_gate(view, target, role):
    """Target selects the observed positive only; no teacher output is consulted."""
    if role == "seller":
        require(len(view["owned_products"]) == 1, "Assessment Seller supports one requested product")
        product = view["owned_products"][0]
        count = product["quote"]["valid_quote_observation_count"]
        shop = product["shop"]
        signals = []
        if count >= 3:
            signals.append({"kind": "valid_quote_count", "n": count})
        if shop["denominator_known_previous_quote"] > 0 and shop["up_products"] + shop["down_products"] > 0:
            signals.append({"kind": "same_shop_change", "up": shop["up_products"], "down": shop["down_products"],
                            "denominator": shop["denominator_known_previous_quote"]})
        return {"protocol": VERSION, "status": "explainable" if signals else "ambiguous", "signals": signals,
                "note": "Observation sufficiency or weak shop activity, not proof of this direction or magnitude."}
    candidates = view["candidate_context"]
    index = history_index(view)
    positive = set(target["clicked_item_ids"] + target["purchased_item_ids"])
    require(len(positive) <= 1 and positive <= {c["item_id"] for c in candidates}, "Expected single-list observed action")
    pairs = list(itertools.combinations(candidates, 2)) if not positive else [
        (next(c for c in candidates if c["item_id"] in positive), c)
        for c in candidates if c["item_id"] not in positive]
    comparisons = [{"left": l["item_id"], "right": r["item_id"],
                    "signals": pair_signals(l, r, view, index)} for l, r in pairs]
    if not positive:
        sufficient = any(p["signals"] for p in comparisons)
    elif comparisons:
        sufficient = all(p["signals"] for p in comparisons)
    else:
        sufficient = any(index.get(next(iter(positive)), {}).get(a) for a in ("click", "purchase"))
    return {"protocol": VERSION, "status": "explainable" if sufficient else "ambiguous",
            "comparisons": comparisons, "signals": [s for p in comparisons for s in p["signals"]],
            "note": "Any-direction contrast for every distractor; may oppose the target. No-action contrasts do not prove no click."}


def _object(properties):
    return {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}


def claims_schema(view, role):
    def variant(kind, fields):
        return _object({"type": {"type": "string", "enum": [kind]}, **fields})
    if role == "seller":
        return {"type": "array", "minItems": 1, "maxItems": 6, "items": {"oneOf": [
            variant("observation_count", {"n": {"type": "integer", "minimum": 0}}),
            variant("shop_change", {k: {"type": "integer", "minimum": 0} for k in ("up", "down", "denominator")})]}}
    candidates = sorted(c["item_id"] for c in view["candidate_context"])
    ids = sorted(set(candidates) | set(history_index(view)))
    item = {"type": "integer", "enum": ids}
    title_item = {"type": "integer", "enum": candidates}
    term = {"type": "string", "minLength": 1, "maxLength": 64}
    return {"type": "array", "minItems": 1, "maxItems": 6, "items": {"oneOf": [
        variant("history_action", {"item_id": item, "action": {"type": "string", "enum": ["click", "purchase"]}}),
        variant("candidate_title_has", {"item_id": title_item, "term": term}),
        variant("candidate_title_lacks", {"item_id": title_item, "term": term})]}}


def assessment_student_request(request, role):
    result = deepcopy(request)
    view = visible_input(result)
    require(result.get("tools", []) == [], "Assessment is fixed context only")
    if role == "customer":
        require("prior_interacted_products" in view, "Assessment requires Customer readable-v1")
    else:
        require(len(view.get("owned_products", [])) == 1 and "quote" in view["owned_products"][0],
                "Assessment requires readable seller-change-v1")
    rationale = result["final_schema"]["properties"]["rationale"]
    outgoing_claims = claims_schema(view, role)
    outgoing_claims.update(maxItems=3 if role=="customer" else 2, uniqueItems=True)
    if role=="customer":
        for branch in outgoing_claims["items"]["oneOf"]:
            if "term" in branch["properties"]:
                branch["properties"]["term"]["maxLength"]=16
    rationale["properties"] = {"claims": outgoing_claims, **rationale["properties"]}
    rationale["required"] = ["claims"] + rationale["required"]
    if role == "seller":
        rationale["properties"] = {key:rationale["properties"][key] for key in
                                   ("claims","evidence","hypothesis","uncertainty")}
        rationale["required"] = list(rationale["properties"])
    result["rationale_protocol"] = VERSION
    require(result["messages"][0]["role"] == "system", "Expected explicit student system instructions")
    system = result["messages"][0]["content"]
    prefix = system.split("\n解释要求", 1)[0] if role == "customer" else system.split("\n输出rationale", 1)[0]
    text = """
证据评估协议 evidence-assessment-v1
先用短claims列出后续文字用到的可核对事实，再写支持和反对证据，最后给出不确定的结论。
claims最多6条；类型、字段、合法ID由解码schema约束。自由文字不得与claims或输入相矛盾。
证据不支持就承认现有信息不足以解释这次选择/调价方向。不必为指定动作辩护，不得用结果反推原因，不提收到的说明。
价格只写历史原值，不写元；未知历史价不是用户不信任，不代表用户看到的价格缺失。
引用只能使用本次可见ID；仅输出rationale和action JSON，先rationale后action。
"""
    text = text.replace("claims最多6条", f"claims最多{3 if role=='customer' else 2}条，不重复")
    if role == "customer":
        text += """
rationale包含claims、stimulus、knowledge、evaluation、evidence_refs。stimulus写需求，knowledge评估证据，evaluation下结论。
history_action只陈述展示的过去点击/购买；candidate_title_has/lacks逐字核对候选标题，term最多16字，只写用于比较的短词，不抄整段标题，不编造属性。
先比较选中项与最强备选，不能仅用共有类目；分不出差异就承认不足，点击与购买分别说明。
未展示不等于从未发生；无历史购买不代表本次不买，购买不必有记录的点击。
无动作不要求证明所有候选都不合适。不确定不自动意味着无动作；基础率只描述这批历史搜索，不代表本次必然行为。
evidence_refs保留三段数组；query是字面量，event:ID和item:ID保持原样。
"""
        rates = view.get("behavior_features", {})
        text += "\n历史基础率（该批历史搜索，非全量用户行为）：" + json.dumps({
            k: rates.get(k) for k in ("history_events", "requests_with_clicks", "requests_with_purchases")}, ensure_ascii=False)
    else:
        text += """
rationale包含claims、hypothesis、evidence、uncertainty。先核对报价次数及同店涨跌分母，再评估维持/上涨/下跌，最后写结论和不足。
evidence为reference/statement对象，引用quote/shop/market中实际可见的块。
observation_count写有效报价观测数；shop_change写上涨数、下跌数和可比商品分母。
单次观测不能说长期稳定；同店活动只是弱信号，不证明本品方向或具体幅度；不编造成本、需求、竞争变化。
类目分位不是同规格可比价格，不能单独解释变价。缺乏支持时明确写证据不足以解释这次变价方向/幅度。
"""
        quote = view["owned_products"][0]["quote"]
        n = quote["valid_quote_observation_count"]
        text += f"\n本商品有效报价观测 {n} 次。历史观测变价{quote['prior_change_count']}次，报价观测分母{n}，相邻观测对最多{max(0,n-1)}。"
        if n < 3:
            text += " 观测少于3次，禁止使用长期/一直/始终/多次等描述。"
    result["messages"][0]["content"] = prefix + "\n" + text
    if role == "customer" and result.get("customer_compact_prompt"):
        from agent_simulation.evaluation.customer_display import short_instructions
        single = "最多选择一个" in system
        result["messages"][0]["content"] = short_instructions(single=single, assessment=True)
    return result


def teacher_request(student, target, role):
    result = deepcopy(student)
    validate_arguments(target, result["final_schema"]["properties"]["action"])
    result["messages"].append({"role": "user", "content":
        "仅供教师的动作条件，不提供给学生。\n指定动作：" +
        json.dumps(target, ensure_ascii=False, separators=(",", ":")) +
        "\n先评估可见证据的支持与反对，再给出结论；不必为该动作辩护。action保持指定值。"
        "解释不了时明确承认信息不足，不以结果作证据，也不提收到的说明。"})
    return result


def narrative(rationale):
    return "\n".join(str(rationale.get(k, "")) for k in
                     ("stimulus", "knowledge", "evaluation", "hypothesis", "evidence", "uncertainty"))


def text_checks(rationale, view, role, *, replay=False):
    text = narrative(rationale)
    reasons = [key for key, pattern in RESULT_PATTERNS.items()
               if key != "outcome_as_evidence" and re.search(pattern, text, re.I)]
    for sentence in re.split(r"[。！？\n]", text):
        if not re.search(RESULT_PATTERNS["outcome_as_evidence"], sentence):
            continue
        # Historical interactions are legitimate evidence. Do not reject the shoe example.
        if re.search(r"历史|此前|曾|过去|之前", sentence) and not re.search(r"仍被|本次|此次|当前|动作设定", sentence):
            continue
        reasons.append("outcome_as_evidence")
    if LONG_TERM.search(text) or (role == "seller" and "多次" in text):
        claims = rationale.get("claims", [])
        observed = view["owned_products"][0]["quote"]["valid_quote_observation_count"] if role=="seller" else 0
        valid = replay and role=="seller" and observed>=3
        valid = valid or (role == "seller" and any(
            c.get("type") == "observation_count" and type(c.get("n")) is int
            and c["n"] >= 3 and c["n"] == view["owned_products"][0]["quote"]["valid_quote_observation_count"]
            for c in claims))
        if not valid:
            reasons.append("unsupported_long_term")
    return sorted(set(reasons))


def validate_claims(rationale, view, role, *, declared_schema=None):
    claims = rationale.get("claims")
    if claims is None:
        return ["missing_claims"]
    try:
        validate_arguments(claims, claims_schema(view, role))
        if declared_schema is not None:
            validate_arguments(claims, declared_schema)
    except (ValueError, TypeError, KeyError):
        return ["invalid_claims_schema"]
    index = history_index(view) if role == "customer" else {}
    titles = {c["item_id"]: c["attributes"].get("item_title", "") for c in view.get("candidate_context", [])}
    reasons = []
    for i, claim in enumerate(claims):
        kind = claim["type"]
        valid = False
        if kind == "history_action":
            valid = index.get(claim["item_id"], {}).get(claim["action"], False)
        elif kind.startswith("candidate_title_"):
            present = normalized(claim["term"]) in normalized(titles[claim["item_id"]])
            valid = bool(claim["term"].strip()) and (present if kind.endswith("_has") else not present)
        elif kind == "observation_count":
            valid = claim["n"] == view["owned_products"][0]["quote"]["valid_quote_observation_count"]
        elif kind == "shop_change":
            shop = view["owned_products"][0]["shop"]
            valid = (claim["up"], claim["down"], claim["denominator"]) == (
                shop["up_products"], shop["down_products"], shop["denominator_known_previous_quote"])
        if not valid:
            reasons.append(f"claim_{i}:{kind}_mismatch")
    return reasons


def legacy_text_probes(rationale, view, role, action):
    """Bounded extraction for old prose replay; not an invented claims migration."""
    if role != "customer":
        return []
    reasons = []
    text = narrative(rationale)
    index = history_index(view)
    if re.search(r"(?:此前|历史|用户)[^。！？\n]{0,90}(?:没有|未有|无)购买记录", text):
        if any(h["purchase"] for h in index.values()):
            reasons.append("prose_false_no_purchase_history")
    for match in re.finditer(r"event:(\d+)[^。！？\n]{0,12}(?:购买|买过)", text):
        event = next((e for e in view.get("history_events", []) if e["event_id"] == "event:" + match[1]), None)
        if event and not event["purchased_items"]:
            reasons.append("prose_click_miswritten_as_purchase")
    titles = {c["item_id"]: normalized(c["attributes"].get("item_title", "")) for c in view["candidate_context"]}
    selected = set(action.get("clicked_item_ids", []) + action.get("purchased_item_ids", []))
    for sentence in re.split(r"[。！？\n]", text):
        match = re.search(r"(?:未|没|不)[^，,。]{0,10}(?:强调|标注|包含)[^，,。]{0,8}" + QUOTED, sentence)
        if not match:
            continue
        term = normalized(match[1])
        mentioned = {i for i in titles if re.search(r"(?<!\d)" + str(i) + r"(?!\d)", sentence[:match.start()])}
        if not mentioned and "其他候选" in sentence:
            mentioned = set(titles) - selected
        if mentioned and any(term in titles[i] for i in mentioned):
            reasons.append("prose_false_candidate_title_lacks")
    return sorted(set(reasons))


def check_assessment(trajectory, *, replay=False):
    request = trajectory.get("student_request")
    require(request, "Assessment requires frozen student_request")
    view = visible_input(request)
    role = trajectory["role"]
    rationale = trajectory["rationale"]
    declared=request.get("final_schema",{}).get("properties",{}).get("rationale",{}).get("properties",{}).get("claims")
    structural = validate_claims(rationale, view, role, declared_schema=declared)
    text = text_checks(rationale, view, role, replay=replay)
    probes = legacy_text_probes(rationale, view, role, trajectory["final_action"])
    # Replay missing claims is schema incompatibility; do not count it as semantic detection.
    semantic = [r for r in structural if r != "missing_claims"] + text + probes
    return {"accepted": not structural and not text and not probes,
            "structural_reasons": structural, "text_reasons": text, "prose_probe_reasons": probes,
            "semantic_detected": bool(semantic), "replay": replay,
            "scope": "Checks listed claims and bounded prose patterns; not complete entailment or preference validation."}
