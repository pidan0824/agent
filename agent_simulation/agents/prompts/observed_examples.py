"""Optional, source-traceable response demonstrations shared by direct and CoT."""
from functools import lru_cache
import json
import os
from pathlib import Path

HEADER = "\nIndependent observed examples\n以下为其他用户的独立历史请求片段与真实动作，不是当前用户经历。候选行依次为商品ID、原始标题片段、原始报价。\n"

@lru_cache(maxsize=1)
def _records():
    path = Path(__file__).with_name("examples") / "customer_observed_v1.json"
    return json.loads(path.read_text(encoding="utf-8"))["records"]

def response_example_block(state):
    mode = os.environ.get("CUSTOMER_RESPONSE_EXAMPLES", "off")
    if mode == "off":
        return ""
    if mode != "observed-v1":
        raise ValueError("CUSTOMER_RESPONSE_EXAMPLES must be off or observed-v1")
    actor = state.get("profile", {}).get("user_id")
    offers = {p["item_id"] for p in state.get("displayed_items", [])}
    examples = [
        row["example"] for row in _records()
        if actor != row["actor_id"] and offers.isdisjoint(row["offer_ids"])
    ]
    if not examples:
        return ""
    return HEADER + "\n".join(
        json.dumps(value, ensure_ascii=False, separators=(",", ":"))
        for value in examples
    ) + "\n"
