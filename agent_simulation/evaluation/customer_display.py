"""Input-only Customer evidence display and short instructions; no target arguments."""
from collections import Counter
from agent_simulation.evaluation.evidence_assessment import known, normalized, query_terms

def relevance(product, candidates, query):
    """Exact candidate, lexical query, brand/leaf match; same shop alone is insufficient."""
    if product.get("item_id") in {p["item_id"] for p in candidates}:
        return 3
    title=normalized(product.get("item_title",""))
    if any(t in title for t in query_terms(query)):
        return 2
    return int(any(known(product.get(k)) and normalized(product[k])==normalized(p.get(k,""))
                   for p in candidates for k in ("brand_name","category_level3_name")))

def evidence_table(view):
    candidates=view["candidate_context"]
    terms=query_terms(view.get("query",""))
    titles={p["item_id"]:normalized(p["attributes"].get("item_title","")) for p in candidates}
    # Maximal literal phrases avoid duplicating every overlapping ngram.
    matches={i:[t for t in terms if t in title and not any(t!=s and t in s and s in title for s in terms)]
             for i,title in titles.items()}
    common=set.intersection(*(set(v) for v in matches.values())) if matches else set()
    history=[]
    for e in view.get("history_events",[]):
        for field,action in (("clicked_items","click"),("purchased_items","purchase")):
            history.extend((p,action,e["event_id"]) for p in e.get(field,[]))
    for p in view.get("prior_interacted_products",{}).get("products",[]):
        for field,action in (("click_occurrences","click"),("purchase_occurrences","purchase")):
            if p.get(field,0)>0:history.append((p,action,"item:"+str(p["item_id"])))
    common_attributes={k:candidates[0]["attributes"][k] for k in ("brand_name","category_level3_name")
        if candidates and known(candidates[0]["attributes"].get(k)) and
        all(normalized(p["attributes"].get(k,""))==normalized(candidates[0]["attributes"][k]) for p in candidates)}
    rows=[]
    for p in candidates:
        item=p["item_id"];attrs=p["attributes"];links=[]
        for old,action,ref in history:
            matched=[key for key in ("brand_name","category_level3_name")
                     if key not in common_attributes and known(attrs.get(key)) and normalized(attrs[key])==normalized(old.get(key,""))]
            same=old["item_id"]==item
            if same or matched:
                links.append({"historical_item_id":old["item_id"],"action":action,
                    "same_item":same,"matched_attributes":matched,"reference":ref,
                    **({"snapshot_occurrences":old.get("click_occurrences" if action=="click" else "purchase_occurrences")}
                       if ref.startswith("item:") else {})})
        # Collapse duplicate links; show strongest exact evidence then bounded alternatives.
        # Prefer snapshot counts for duplicate item/action matches; never add event counts.
        links.sort(key=lambda v:not v["reference"].startswith("item:"))
        unique={}
        for link in links:
            unique.setdefault((link["historical_item_id"],link["action"]),link)
        links=sorted(unique.values(),key=lambda v:(not v["same_item"],v["action"]!="purchase",v["reference"],v["historical_item_id"]))
        rows.append({"item_id":item,"query_terms":sorted(set(matches[item])-common),
                     "history_evidence":links[:3],"additional_matching_records":max(0,len(links)-3)})
    return {"protocol":"candidate-evidence-v1","common_query_terms":sorted(common),"common_candidate_attributes":common_attributes,"candidates":rows,
            "meaning":"字面匹配和已记录行为，非偏好结论；未列出不等于从未发生。"}

def short_instructions(*, direct=False, single=False, assessment=False):
    text="""根据查询、候选和历史预测点击与购买。分别判断两种行为，允许无动作或仅购买。
比较候选的具体差异，把历史依据与候选属性对应；共有属性只说明共同相关性。证据表是事实索引，不是选择规则。
价格使用各商品自己的历史原值，单位未确认；未知价不参与比较。缺失为未知，历史快照和事件次数不相加，时间索引仅表示先后。
"""
    text += "合计最多选择一个候选商品。\n" if single else "动作ID来自候选。\n"
    if direct:return text+"仅输出动作JSON。"
    text += """用中文简述：stimulus写需求；knowledge比较有依据的候选差异；evaluation分别判断点击与购买。
无法区分时直接说明不足，保留可能性；既往行为和本次结果不能混用，不为指定动作编造依据。
按schema输出rationale和action；evidence_refs引用可见query、event:ID或item:ID。"""
    if assessment:text+="\nclaims只列解释实际用到的可核对事实，遵循schema数量与类型；标题term逐字核对。"
    return text
