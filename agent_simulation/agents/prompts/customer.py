"""Render shopping history, offers and responses as Customer messages."""

from agent_simulation.agents.prompts.instructions import (
    CUSTOMER_STEPS, FACT_RULES, HISTORY_NOTE, VALUE_NOTE, TABLE_NOTE, MEMORY_NOTE, TITLE_NOTE,
    QUERY_TASK,
    QUERY_OUTPUT,
    RESPONSE_SYSTEM,
)

import json
from agent_simulation.agents.prompts.context_format import answer_message, compact_json, pack

REPRESENTATION = "customer-shared-attributes-v3"

TABLE_PATHS = frozenset({
    ("behavioral_summary", "item_details"), ("behavioral_summary", "related_items"),
    ("displayed_items",), ("candidate_comparison", "items"),
    ("short_term_memory", "query_trace"),
})

QUERY_RUNTIME_TASK = 'Task\nYou are an e-commerce customer. Use your profile, shopping history and experience to choose search, wait or exit this Episode. For search, generate a Chinese query and preserve original product and brand names.\n'

QUERY_RUNTIME_OUTPUT = '\nOutput\nChoose one action for this global Tick. To search, return a JSON object with exactly one key, query, containing your specific Chinese product search query. To wait until the next Tick, return {"action":"no_action"}. To leave this Episode, return {"action":"exit"}. Decide from your profile, current index and history. Search leads to a separate displayed-list response; exit can be chosen at the next Tick. Empty click or purchase sets do not mean exit. Return only the chosen action, without placeholders or explanation.'


from agent_simulation.agents.prompts.customer_legacy import decode_input


def messages(
    state, target=None, *, response=False, query_output=QUERY_OUTPUT, query_task=QUERY_TASK,
    prepared_history=None, prepared_evidence=None, prepared_examples=None,
):
    from agent_simulation.agents.context.shopping import project_customer
    visible = project_customer(state, query=not response) if prepared_evidence is None else prepared_evidence
    # Keep event-to-product relationships readable; legacy encoders remain for old artifacts.
    shown = dict(visible)
    if prepared_history is not None:
        shown.update({key: json.loads(value) for key, value in prepared_history.items()})
    if response and "displayed_items" in shown:
        from agent_simulation.agents.context.customer_evidence import candidate_comparison
        candidate_comparison(shown)
        front = ("query", "displayed_items", "response_action_mode", "candidate_view", "candidate_comparison")
        shown = {**{key: shown[key] for key in front if key in shown},
                 **{key: value for key, value in shown.items() if key not in front}}
    if response and 'short_term_memory' in shown:
        memory = shown['short_term_memory']
        shown['short_term_memory'] = {
            **{k: memory[k] for k in ('recent_search_statistics',) if k in memory},
            **{k: v for k, v in memory.items() if k != 'recent_search_statistics'},
        }
    content = compact_json(pack(shown, table_paths=TABLE_PATHS))
    notes = TABLE_NOTE if '"$table":{' in content else VALUE_NOTE
    if '"history_encoding":' in content:
        notes += " " + HISTORY_NOTE
    if '"title_ref"' in content:
        notes += " " + TITLE_NOTE
    if not response and visible.get("behavioral_summary"):
        notes += " Background titles may be omitted; use their brands and categories together with the shopping history."
    if visible.get("long_term_memory"):
        notes += " " + MEMORY_NOTE
    if '"display_categories":' in content:
        notes += " Current offers use category_ref to index display_categories (zero-based)."
    result = [
        {
            "role": "system",
            "content": (
                RESPONSE_SYSTEM
                if response
                else query_task + FACT_RULES + CUSTOMER_STEPS + query_output
            )
            + "\n"
            + notes,
        },
        {
            "role": "user",
            "content": content,
        },
    ]
    if response:
        from agent_simulation.agents.prompts.observed_examples import response_example_block
        examples = response_example_block(state) if prepared_examples is None else prepared_examples
        if examples:
            result[0]["content"] = result[0]["content"].replace(
                "\nOutput\n", examples + "\nOutput\n", 1)
    if response and state.get("response_action_mode") == "single_item":
        result[0]["content"] = result[0]["content"].replace(
            "Each set may independently be empty or contain multiple currently displayed item IDs.",
            "Across both sets choose at most one distinct displayed item; either set may be empty.")
    if target is not None:
        result.append(answer_message(target))
    return result


def customer_decision_messages(
    context, *, response=False, prepared_history=None, prepared_evidence=None,
):
    return messages(
        context,
        response=response, prepared_history=prepared_history, prepared_evidence=prepared_evidence,
        query_output=(QUERY_RUNTIME_OUTPUT if "decision_time" in context else QUERY_OUTPUT),
        query_task=(QUERY_RUNTIME_TASK if "decision_time" in context else QUERY_TASK),
    )
