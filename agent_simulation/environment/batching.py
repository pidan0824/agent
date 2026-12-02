"""Fit the ordered Customer display into the model's input budget."""

from copy import deepcopy

from agent_simulation.agents.context.shopping import project_customer
from agent_simulation.agents.prompts.customer import messages
from agent_simulation.agents.prompts.observed_examples import response_example_block
from agent_simulation.agents.context import prepare_customer_history as prepare_history
from agent_simulation.data.common import require
from agent_simulation.inference.requests import ContextCapacityError, input_token_budget, model_policy, prompt_tokens


def response_batch_policy():
    policy = model_policy()
    return {"method": "prompt-tokens-v1", "context_limit": policy["context_limit"],
            "reserved_output_tokens": policy["reserved_output_tokens"]}


def response_batches(state, tokenizer, *, max_output_tokens=0, prepared_history=None,
                     response_style="direct", reserved_input_tokens=0):
    """Return direct messages, sizing slices for the actual requested output style."""
    require(response_style in ("direct", "cot"), "Unknown response style")
    require("candidate_batch" not in state, "Response already partitioned")
    items = state["displayed_items"]
    require(len({p["item_id"] for p in items}) == len(items), "Duplicate exposure item")
    require(type(reserved_input_tokens) is int and reserved_input_tokens >= 0, "Invalid input appendix reserve")
    budget = input_token_budget(max_output_tokens) - reserved_input_tokens
    require(budget > 0, "Input appendix reserve exhausts context budget")
    visible = project_customer(state)
    history = prepare_history(visible) if prepared_history is None else prepared_history
    products = {p["item_id"]: p for p in visible["displayed_items"]}
    # Filter once against the full request, before trying any candidate slices.
    examples = response_example_block(state)

    def render(view):
        evidence = {**visible, "displayed_items": [products[p["item_id"]] for p in view["displayed_items"]]}
        if "candidate_batch" in view:
            evidence["candidate_batch"] = {"request_item_count": len(items)}
        prompt = messages(view, response=True, prepared_history=history, prepared_evidence=evidence,
                          prepared_examples=examples)
        measured = prompt
        if response_style == "cot":
            from agent_simulation.agents.context.requests import freeze_request
            measured = freeze_request(view, stage="response", messages=prompt, style="cot")["messages"]
        return prompt, len(prompt_tokens(measured, [], tokenizer))

    prompt, size = render(state)
    if size <= budget:
        return [(deepcopy(state), prompt)]
    if len(items) <= 1:
        raise ContextCapacityError(f"Customer Response needs {size} input tokens with a budget of {budget}")

    batches = []
    start = 0
    while start < len(items):
        # Find a fitting consecutive prefix. Only the probed prompts can be emitted.
        low, high = start + 1, len(items)
        best = None
        while low <= high:
            end = (low + high) // 2
            view = {**state, "displayed_items": items[start:end],
                    "candidate_batch": {"request_item_count": len(items)}}
            prompt, size = render(view)
            if size <= budget:
                best = end, view, prompt
                low = end + 1
            else:
                high = end - 1
        if best is None:
            raise ContextCapacityError(
                f"Customer Response with only item {items[start]['item_id']} "
                f"needs {size} input tokens with a budget of {budget}"
            )
        start, view, prompt = best
        batches.append((deepcopy(view), prompt))

    for index, (view, _) in enumerate(batches, 1):
        view["candidate_batch"].update(index=index, count=len(batches))
    return batches
