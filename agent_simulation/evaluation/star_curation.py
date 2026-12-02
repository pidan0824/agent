"""Versioned exposure-price Customer input and STaR curation; all transforms are offline."""

from collections import Counter
from copy import deepcopy
import hashlib
import json
import math
import re

from agent_simulation.agents.schemas import validate_arguments, strict_json
from agent_simulation.data.common import require
from agent_simulation.evaluation.customer_contract import single_item_schema
from agent_simulation.evaluation.customer_display import relevance
from agent_simulation.evaluation.evidence_assessment import (
    normalized,
    known,
    query_terms,
    claims_schema,
    history_index,
    text_checks,
    legacy_text_probes,
    validate_claims,
)
from agent_simulation.evaluation.trajectories import digest

from agent_simulation.evaluation.star_requests import (
    LEGACY_VERSION, FINITE_VERSION, VERSION, freeze_condition, record_prompt_matches, request_for,
)
CONTEXT = "customer-exposure-v1"
from agent_simulation.agents.context.requests import PROTOCOL as SHARED_VERSION


def encoded(v):
    return json.dumps(v, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def customer_view(inp, exposures, *, session_id):
    """No target argument. Exposures contain only request/actor/item/time/price facts."""
    cutoff = inp["history_cutoff_exclusive"]
    actor = inp["profile"]["user_id"]
    products = inp["displayed_items"]
    ids = [p["item_id"] for p in products]
    require(len(ids) == len(set(ids)) and bool(ids), "Empty/duplicate candidates")
    require(len(exposures) == len(ids), "Exposure coverage differs")
    prices = {}
    sessions = set()
    for row in exposures:
        require(
            row["user_id"] == actor
            and row["time_index"] == cutoff
            and row["session_id"] == session_id,
            "Exposure actor/time/request differs",
        )
        require(
            row["item_id"] in ids and row["item_id"] not in prices,
            "Foreign/duplicate exposure",
        )
        value = row["price_raw"]
        require(value is None or type(value) in (int, float), "Bad raw price")
        prices[row["item_id"]] = (
            value if value is not None and math.isfinite(value) and value > 0 else None
        )
        sessions.add(row["session_id"])
    require(len(sessions) == 1, "Mixed exposure requests")

    def clean(p):
        return {
            k: deepcopy(p[k])
            for k in (
                "item_id",
                "item_title",
                "brand_name",
                "category_level2_name",
                "category_level3_name",
                "seller_name",
                "price_raw",
            )
            if k in p
        }

    query = inp["query"]
    terms = query_terms(query)

    def related(p):
        return bool(
            relevance(p, products, query)
            or any(
                known(p.get(k)) and p.get(k) == q.get(k)
                for q in products
                for k in ("category_level2_name", "category_level3_name")
            )
        )

    events = []
    folded = Counter()
    history = inp["short_term_memory"]["search_history"]
    for event in history:
        require(
            event["time_index"] < cutoff and event.get("user_id", actor) == actor,
            "Foreign/future history",
        )
        relevant_query = normalized(event.get("query", "")) == normalized(query) or any(
            t in normalized(event.get("query", "")) for t in terms
        )
        old = [
            p for k in ("clicked_items", "purchased_items") for p in event.get(k, [])
        ]
        if relevant_query or any(related(p) for p in old):
            events.append(
                {
                    "event_id": "event:" + str(event["session_id"]),
                    "time_index": event["time_index"],
                    "query": event.get("query", ""),
                    **{
                        k: [clean(p) for p in event.get(k, [])]
                        for k in ("clicked_items", "purchased_items")
                    },
                }
            )
        else:
            for p in old:
                folded[
                    (
                        p.get("category_level3_name")
                        if known(p.get("category_level3_name"))
                        else p.get("category_level2_name", "未知")
                    )
                ] += 1
    summary = inp.get("behavioral_summary") or {}
    if summary:
        require(
            summary["observed_time_index"] < cutoff
            and summary.get("user_id", actor) == actor,
            "Future/foreign snapshot",
        )
    clicks = Counter(summary.get("recent_clicked_item_ids", []))
    buys = Counter(summary.get("recent_purchased_item_ids", []))
    detail = {p["item_id"]: p for p in summary.get("item_details", [])}
    snapshot = []
    snapfold = Counter()
    for item in dict.fromkeys([*clicks, *buys]):
        p = detail.get(item, {"item_id": item})
        if related(p):
            snapshot.append(
                {
                    **clean(p),
                    "click_occurrences": clicks[item],
                    "purchase_occurrences": buys[item],
                }
            )
        else:
            snapfold[
                (
                    p.get("category_level3_name")
                    if known(p.get("category_level3_name"))
                    else p.get("category_level2_name", "未知")
                )
            ] += 1
    candidates = []
    for p in products:
        attrs = clean(p)
        attrs.pop("item_id")
        attrs.pop("price_raw", None)
        candidates.append(
            {
                "item_id": p["item_id"],
                "attributes": attrs,
                "price_raw": prices[p["item_id"]],
            }
        )
    view = {
        "context_protocol": CONTEXT,
        "query": query,
        "profile": {k: v for k, v in inp["profile"].items() if k != "user_id"},
        "behavior_features": {
            "history_events": len(history),
            "requests_with_clicks": sum(bool(e.get("clicked_items")) for e in history),
            "requests_with_purchases": sum(
                bool(e.get("purchased_items")) for e in history
            ),
        },
        "history_events": events,
        "prior_interacted_products": {"products": snapshot},
        "other_history_summary": {
            "search_events": len(history) - len(events),
            "event_interaction_category_counts": dict(sorted(folded.items())),
            "snapshot_product_category_counts": dict(sorted(snapfold.items())),
            "note": "搜索事件与快照分别统计，有重叠，不相加。",
        },
        "candidate_context": candidates,
    }
    view["candidate_comparison"] = comparison_table(view)
    return view


def comparison_table(view):
    cs = view["candidate_context"]
    idx = history_index(view)
    terms = query_terms(view["query"])
    present = {
        p["item_id"]: {
            t for t in terms if t in normalized(p["attributes"].get("item_title", ""))
        }
        for p in cs
    }
    prices = [p["price_raw"] for p in cs if p["price_raw"] is not None]
    rows = []
    for p in cs:
        item = p["item_id"]
        attrs = p["attributes"]
        unique = present[item] - set().union(
            *(v for i, v in present.items() if i != item)
        )
        unique = sorted(t for t in unique if not any(t != s and t in s for s in unique))
        matches = {}
        for action in ("click", "purchase"):
            for key in ("category_level2_name", "category_level3_name", "seller_name"):
                value = attrs.get(key)
                found = sorted(
                    {
                        i
                        for i, h in idx.items()
                        if h[action]
                        and known(value)
                        and any(
                            normalized(a.get(key, "")) == normalized(value)
                            for a in h["attributes"]
                        )
                    }
                )
                if found:
                    name = {
                        "category_level2_name": "category2",
                        "category_level3_name": "category3",
                        "seller_name": "shop",
                    }[key]
                    matches[action + "_" + name] = found
        rows.append(
            {
                "item_id": item,
                "price_rank_ascending": (
                    1 + sum(v < p["price_raw"] for v in prices)
                    if p["price_raw"] is not None
                    else None
                ),
                "known_price_count": len(prices),
                "unique_query_terms": unique,
                "past_same_item_click": bool(idx.get(item, {}).get("click")),
                "past_same_item_purchase": bool(idx.get(item, {}).get("purchase")),
                "history_matching_item_ids": matches,
            }
        )
    return rows


def instructions(role):
    common = """1. 仅使用输入事实，不编造属性、历史行为或差异；claims只列正文实际用到的事实，不重复。
2. 数字保留来源原值，货币单位未确认，不写“元”；缺失价格记未知，不参与排名。
"""
    if role == "customer":
        return (
            common
            + """3. 比较本列表候选的独有查询词、当次曝光价格、历史类目/店铺和同商品交互；历史事件与快照有重叠，次数不相加。
4. 点击、购买分别判断，可无动作或仅购买；合计最多选一个商品。
5. 证据不足就承认不足，不用已知结果反推原因。按schema用中文输出claims和简短比较，再给action；引用可见ID。"""
        )
    return (
        common
        + """3. 用quote/shop/market的实际变化信号比较涨跌依据；先核对观测次数与同店分母。
4. 保持、上涨、下跌分别判断，幅度须有依据。
5. 证据不足就承认不足，不用已知结果反推原因。按schema用中文输出claims和简短解释，再给action；引用可见块。"""
    )


def student_request(view, role, base=None, *, protocol=VERSION):
    require(protocol in (LEGACY_VERSION, FINITE_VERSION, VERSION), "Unknown STaR protocol")
    if role == "customer":
        from agent_simulation.agents.prompts.customer_ekb import COMPACT_EKB_SCHEMA

        rationale = deepcopy(COMPACT_EKB_SCHEMA)
        action = single_item_schema([p["item_id"] for p in view["candidate_context"]])
        refs = (
            {"query"}
            | {e["event_id"] for e in view["history_events"]}
            | {
                "item:" + str(i)
                for i in set(history_index(view))
                | {p["item_id"] for p in view["candidate_context"]}
            }
        )
        for part in rationale["properties"]["evidence_refs"]["properties"].values():
            part["items"] = {"type": "string", "enum": sorted(refs)}
    else:
        rationale = deepcopy(base["final_schema"]["properties"]["rationale"])
        action = deepcopy(base["final_schema"]["properties"]["action"])
    claims = claims_schema(view, role)
    claims.pop("maxItems", None)
    claims["minItems"] = 0
    rationale["properties"] = {
        "claims": claims,
        **{k: v for k, v in rationale["properties"].items() if k != "claims"},
    }
    rationale["required"] = ["claims"] + [k for k in rationale["required"] if k != "claims"]
    if protocol in (FINITE_VERSION, VERSION):
        from agent_simulation.evaluation.star_claims import claim_map_schema

        rationale["properties"] = {
            **{k: v for k, v in rationale["properties"].items() if k != "claims"},
            "claims": claim_map_schema(view, role),
        }
        rationale["required"] = [k for k in rationale["required"] if k != "claims"] + [
            "claims"
        ]
        if role == "customer":
            for part in rationale["properties"]["evidence_refs"]["properties"].values():
                part["maxItems"] = len(refs)
    schema = {
        "type": "object",
        "properties": {"rationale": rationale, "action": action},
        "required": ["rationale", "action"],
        "additionalProperties": False,
    }
    from agent_simulation.evaluation.star_claims import (
        instructions as claim_instructions,
    )

    from agent_simulation.evaluation.star_consistency import (
        instructions as consistency_instructions,
    )

    return {
        "messages": [
            {
                "role": "system",
                "content": (
                    instructions(role)
                    if protocol == LEGACY_VERSION
                    else (
                        claim_instructions(role)
                        if protocol == FINITE_VERSION
                        else consistency_instructions(view, role)
                    )
                ),
            },
            {"role": "user", "content": encoded(view)},
        ],
        "tools": [],
        "final_schema": schema,
        "rationale_protocol": protocol,
    }



def eligible(case):
    if case["role"] == "customer":
        return True
    item = str(case["target"]["prices"][0]["item_id"])
    return case["target"]["prices"][0]["price_raw"] != case["previous_prices"][item]


def check_output(case, record):
    """Recompute all facts/claims; no serialized accepted flag is trusted."""
    if case["student_request"].get("rationale_protocol") == SHARED_VERSION:
        from agent_simulation.evaluation.shared_context import check_output as shared_check
        return shared_check(case, record)
    reasons = []
    valid = False
    exact = False
    if record.get("generation_error"):
        reasons.append("incomplete_generation")
    try:
        require(
            record["messages"][:-1]
            == request_for(case, record["generation_mode"])["messages"],
            "Prompt mismatch",
        )
        last = record["messages"][-1]
        require(
            last["role"] == "assistant" and not last.get("tool_calls"),
            "Invalid final message",
        )
        value = strict_json(last["content"])
        if case["student_request"].get("rationale_protocol") == VERSION:
            from agent_simulation.evaluation.star_consistency import text_flags

            reasons.extend(
                text_flags(value["rationale"], case["view"], case["role"], value["action"])
            )
        validate_arguments(value, case["student_request"]["final_schema"])
        valid = True
        action = value["action"]
        r = value["rationale"]
        view = case["view"]
        role = case["role"]
        from agent_simulation.agents.actions import actions_equal
        exact = actions_equal(action, case["target"])
        if not exact:
            reasons.append("observed_action_mismatch")
        if case["student_request"].get("rationale_protocol") in (
            FINITE_VERSION,
            VERSION,
        ):
            from agent_simulation.evaluation.star_claims import (
                expanded_claims,
                leakage_hits,
            )

            reasons.extend(leakage_hits(r))
            r = {**r, "claims": expanded_claims(r["claims"], view, role)}
        claims = r["claims"]
        normalized_claims = [
            encoded(
                {k: normalized(v) if k == "term" else v for k, v in sorted(c.items())}
            )
            for c in claims
        ]
        if len(set(normalized_claims)) != len(claims):
            reasons.append("duplicate_claim")
        # Validate one at a time to reuse factual checks without old array count caps.
        for claim in claims:
            reasons.extend(validate_claims({"claims": [claim]}, view, role))
        reasons.extend(text_checks(r, view, role))
        reasons.extend(legacy_text_probes(r, view, role, action))
        if role == "customer":
            refs = (
                {"query"}
                | {e["event_id"] for e in view["history_events"]}
                | {
                    "item:" + str(i)
                    for i in set(history_index(view))
                    | {p["item_id"] for p in view["candidate_context"]}
                }
            )
            require(
                all(ref in refs for vs in r["evidence_refs"].values() for ref in vs),
                "Invisible reference",
            )
            if not any(r["evidence_refs"].values()):
                reasons.append("no_evidence_reference")
            from agent_simulation.evaluation.customer_evidence import price_claim_flags

            facts = {
                str(p["item_id"]): {
                    "kind": "product",
                    "item_id": p["item_id"],
                    "field": "price_raw",
                    "value": p["price_raw"],
                }
                for p in view["candidate_context"]
            }
            # The legacy numeric probe uses word boundaries. Add whitespace around
            # numbers so Chinese-adjacent IDs/prices are checked too, without
            # changing the historical-price checker used by old protocols.
            prose = {
                k: re.sub(r"(\d+(?:\.\d+)?)", r" \1 ", r[k])
                for k in ("stimulus", "knowledge", "evaluation")
            }
            reasons.extend(
                x
                for x in price_claim_flags(prose, facts)
                if x != "historical_price_presented_without_time_qualification"
            )
        else:
            if not r.get("evidence"):
                reasons.append("no_evidence_reference")
        # Curated prose verdicts remain separate from machine acceptance.
        if record.get("semantic_review", {}).get("verdict") == "fail":
            reasons.append("semantic_review_failed")
    except (ValueError, KeyError, TypeError, IndexError) as e:
        reasons.append("invalid_contract:" + str(e))
    return {
        "accepted": not reasons,
        "valid_format": valid,
        "exact_action": exact,
        "reasons": sorted(set(reasons)),
        "semantic_status": record.get("semantic_review", {}).get(
            "verdict", "not_reviewed"
        ),
    }


def plan(cases, records=(), *, k=8, fallback_k=1, seed=20261129):
    require(
        type(k) is int and type(fallback_k) is int and k > 0 and fallback_k > 0,
        "Positive sample counts required",
    )
    by_case = {c["case_id"]: c for c in cases}
    seen = {}
    require(len(by_case) == len(cases), "Duplicate case ID")
    for r in records:
        require(r["case_id"] in by_case, "Foreign record")
        require(
            r["generation_mode"] in ("blind", "answer_conditioned"),
            "Unknown generation mode",
        )
        key = (r["case_id"], r["generation_mode"], r["sample_index"])
        require(key not in seen, "Duplicate attempt")
        require(
            type(r["sample_index"]) is int
            and 0
            <= r["sample_index"]
            < (k if r["generation_mode"] == "blind" else fallback_k),
            "Invalid sample index",
        )
        seen[key] = r
    jobs = []
    for c in cases:
        require(
            c["source_split"] == "train" and c["partition"] == "fit",
            "Training curation uses fit only",
        )
        if not eligible(c):
            require(
                not any(key[0] == c["case_id"] for key in seen),
                "Keep-price Seller must have no CoT attempts",
            )
            continue
        blind = [seen.get((c["case_id"], "blind", i)) for i in range(k)]
        good = any(r and check_output(c, r)["accepted"] for r in blind)
        fallback_present = any(
            key[0] == c["case_id"] and key[1] == "answer_conditioned" for key in seen
        )
        require(
            not fallback_present or (all(blind) and not good),
            "Premature/unnecessary STaR fallback",
        )
        mode = "blind" if not all(blind) else "answer_conditioned"
        count = k if mode == "blind" else fallback_k
        if mode == "answer_conditioned" and good:
            continue
        for i in range(count):
            if (c["case_id"], mode, i) in seen:
                continue
            stable = int(
                hashlib.sha256(
                    f"{seed}:{c['case_id']}:{mode}:{i}".encode()
                ).hexdigest()[:8],
                16,
            )
            jobs.append(
                {
                    "case_id": c["case_id"],
                    "generation_mode": mode,
                    "sample_index": i,
                    "temperature": 0.7,
                    "seed": stable,
                    "request": request_for(c, mode),
                }
            )
    return jobs


def export_rows(cases, records, *, k=8, fallback_k=1):
    require(
        not plan(cases, records, k=k, fallback_k=fallback_k),
        "Incomplete blind/fallback attempts",
    )
    release_id = digest(
        [(c["case_id"], c["student_request"]["messages"], c["target"]) for c in cases]
    )
    result = {
        "sft_blind": [],
        "sft_answer_conditioned": [],
        "action_only": [],
        "dpo_blind": [],
        "decisions": [],
    }
    for c in cases:
        base = {
            **{
                key: c[key]
                for key in (
                    "actor_id",
                    "source_request_id",
                    "scene_id",
                    "candidate_item_ids",
                    "dataset_manifest_sha256",
                    "evaluation_protocol",
                    "source_response_target",
                    "candidate_sampling",
                    "price_policy",
                )
                if key in c
            },
            "case_id": c["case_id"],
            "role": c["role"],
            "stage": c.get("stage", "response" if c["role"] == "customer" else "seller"),
            **({"context_sha256": c["context_sha256"]} if "context_sha256" in c else {}),
            "source_split": "train",
            "partition": "fit",
            "tools": [],
            "curation_protocol": c["student_request"].get(
                "rationale_protocol", LEGACY_VERSION
            ),
            "rationale_protocol": c["student_request"].get(
                "rationale_protocol", LEGACY_VERSION
            ),
            "initial_state_id": digest(c["student_request"]["messages"]),
        }
        rs = [r for r in records if r["case_id"] == c["case_id"]]
        accepted = []
        rejected = []
        dedup = set()
        for r in sorted(rs, key=lambda r: (r["generation_mode"], r["sample_index"])):
            check = check_output(c, r)
            result["decisions"].append(
                {
                    "case_id": c["case_id"],
                    "generation_mode": r["generation_mode"],
                    "sample_index": r["sample_index"],
                    **check,
                }
            )
            if check["accepted"]:
                content = r["messages"][-1]["content"]
                key = (r["generation_mode"], content)
                if key in dedup:
                    continue
                dedup.add(key)
                accepted.append(r)
                result["sft_" + r["generation_mode"]].append(
                    {
                        **base,
                        "generation_mode": r["generation_mode"],
                        "messages": deepcopy(c["student_request"]["messages"])
                        + [deepcopy(r["messages"][-1])],
                        "teacher_prompt_sha256": digest(r["messages"][:-1]),
                        "check": check,
                        "trajectory_id": digest(
                            [c["case_id"], r["generation_mode"], content]
                        ),
                        "response_style": "cot",
                        "sft_objective": "cot",
                        "min_rationale_scenes": 1,
                        "comparison_id": digest(
                            [release_id, c["role"], r["generation_mode"]]
                        ),
                        "action_mode": (
                            c.get("action_mode", "single_item" if c["role"] == "customer" else "prices")
                        ),
                    }
                )
            elif (
                check["valid_format"]
                and r["generation_mode"] == "blind"
                and not r.get("generation_error")
            ):
                key = ("rejected", r["messages"][-1]["content"])
                if key not in dedup:
                    dedup.add(key)
                    rejected.append((r, check))
        blind = [r for r in accepted if r["generation_mode"] == "blind"]
        if blind:
            chosen = blind[0]
            for rejected_row, check in rejected:
                if chosen["messages"][-1]["content"] == rejected_row["messages"][-1]["content"]:
                    continue
                result["dpo_blind"].append(
                    {
                        **base,
                        "generation_mode": "blind",
                        "prompt": deepcopy(c["student_request"]["messages"]),
                        "chosen": [deepcopy(chosen["messages"][-1])],
                        "rejected": [deepcopy(rejected_row["messages"][-1])],
                        "chosen_trajectory_id": digest(
                            [c["case_id"], "blind", chosen["messages"][-1]["content"]]
                        ),
                        "rejected_trajectory_id": digest(
                            [
                                c["case_id"],
                                "blind",
                                rejected_row["messages"][-1]["content"],
                            ]
                        ),
                        "rejection_reasons": check["reasons"],
                        "preference_scope": "observed-action/checked-fact preference, not unobserved user dislike",
                    }
                )
        if not accepted:
            prompt = deepcopy(c.get("direct_request", c["student_request"])["messages"])
            if "direct_request" not in c:
                prompt[0]["content"] = "根据给定事实输出action动作JSON，不输出解释。"
            result["action_only"].append(
                {
                    **base,
                    "generation_mode": "observed_action",
                    "messages": prompt
                    + [{"role": "assistant", "content": encoded(c["target"])}],
                    "trajectory_id": digest(
                        [c["case_id"], "observed_action", c["target"]]
                    ),
                    "response_style": "direct",
                    "sft_objective": "action_only",
                    "comparison_id": digest([release_id, c["role"], "observed_action"]),
                    "reason": (
                        "seller_keep" if not eligible(c) else "no_accepted_rationale"
                    ),
                }
            )
    return result


def rebuild_case(case):
    """Recheck the frozen sidecar before planning or exporting."""
    protocol = case["student_request"].get("rationale_protocol", LEGACY_VERSION)
    if case["role"] == "customer":
        view = customer_view(
            case["source_input"],
            case["exposures"],
            session_id=case["source_request_id"],
        )
        request = student_request(view, "customer", protocol=protocol)
    else:
        from agent_simulation.evaluation.seller_readable import readable_view
        from experiments.cot_sft_pilot import decision_request

        view = readable_view(case["context"])
        request = student_request(
            view, "seller", decision_request(case, "concise"), protocol=protocol
        )
    require(
        case["view"] == view and case["student_request"] == request,
        "Frozen context/request changed",
    )
    if protocol in (FINITE_VERSION, VERSION):
        for properties in (
            lambda r: r["final_schema"]["properties"],
            lambda r: r["final_schema"]["properties"]["rationale"]["properties"],
        ):
            require(
                list(properties(case["student_request"])) == list(properties(request)),
                "V2 decoder property order changed",
            )
    from agent_simulation.agents.schemas import validate_arguments

    validate_arguments(case["target"], request["final_schema"]["properties"]["action"])

