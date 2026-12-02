"""Customer and Seller action schemas shared by supervision and the environment."""

from copy import deepcopy
from agent_simulation.agents.schemas import ID, IDS, function
from agent_simulation.data.common import require


SEARCH_PRODUCTS = function(
    "search_products",
    "Submit a product search query to retrieve the platform's current product list.",
    {"query": {"type": "string", "minLength": 1}},
    ["query"],
)

SUBMIT_RESPONSE = function(
    "submit_response",
    "Submit click and purchase sets drawn from the current displayed products; either set may be empty.",
    {"clicked_item_ids": IDS, "purchased_item_ids": IDS},
    ["clicked_item_ids", "purchased_item_ids"],
)


def validate_response(response, displayed_ids):
    """Validate a proposed response without inventing a response or recording a purchase."""
    require(
        set(response) == {"clicked_item_ids", "purchased_item_ids"}, "Unexpected response fields"
    )
    allowed = set(displayed_ids)
    for ids in response.values():
        require(
            isinstance(ids, list) and all(type(i) is int and i > 0 for i in ids),
            "Invalid response IDs",
        )
        selected = set(ids)
        require(len(ids) == len(selected), "Duplicate response IDs")
        require(selected <= allowed, "Response selects an unshown item")
    return deepcopy(response)


SUBMIT_PRICES = function(
    "submit_prices",
    "Submit prices for selected owned products on the stored numerical scale; an empty list requests no changes.",
    {
        "prices": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "item_id": ID,
                    "price_raw": {"type": "number", "exclusiveMinimum": 0},
                },
                "required": ["item_id", "price_raw"],
                "additionalProperties": False,
            },
        }
    },
    ["prices"],
)


def price_schema(item_ids=None, *, allow_unknown=False):
    """Bind a JSON quote to its targets and, in simulation, allow unknown prices."""
    schema = deepcopy(SUBMIT_PRICES["function"]["parameters"])
    prices = schema["properties"]["prices"]
    fields = prices["items"]["properties"]
    if item_ids is not None:
        require(item_ids and len(item_ids) == len(set(item_ids))
                and all(type(item) is int and item > 0 for item in item_ids), "Invalid price targets")
        prices.update(minItems=len(item_ids), maxItems=len(item_ids))
        fields["item_id"]["enum"] = sorted(item_ids)
    if allow_unknown:
        fields["price_raw"] = {"anyOf": [fields["price_raw"], {"type": "null"}]}
    return schema


def single_item_actions(ids):
    actions = [{"clicked_item_ids": [], "purchased_item_ids": []}]
    for item in ids:
        for click, purchase in ((True, False), (False, True), (True, True)):
            actions.append({"clicked_item_ids": [item] if click else [],
                            "purchased_item_ids": [item] if purchase else []})
    return actions


def single_item_schema(ids, *, compact=False):
    actions = single_item_actions(ids)
    # Compact prompt notation; keep the existing decoder/validator contract by default.
    return {"enum": actions} if compact else {"anyOf": [{"const": action} for action in actions]}



def normalize_response_sets(value):
    """Remove repeated IDs without changing a Response's selected item sets."""
    normalized = deepcopy(value)
    if not isinstance(normalized, dict):
        return normalized, []
    action = normalized.get("action", normalized)
    fields = {"clicked_item_ids", "purchased_item_ids"}
    if not isinstance(action, dict) or set(action) != fields:
        return normalized, []
    changes = []
    for field in sorted(fields):
        ids = action[field]
        if not isinstance(ids, list) or not all(type(item) is int and item > 0 for item in ids):
            continue
        unique = list(dict.fromkeys(ids))
        if unique != ids:
            changes.append(dict(kind="deduplicate_response_ids", field=field,
                                before=list(ids), after=unique))
            action[field] = unique
    return normalized, changes


def canonical_action(action):
    """Normalize ordering only; callers still validate the action schema first."""
    if set(action) == {"clicked_item_ids", "purchased_item_ids"}:
        return {key: sorted(ids) for key, ids in action.items()}
    if set(action) == {"prices"}:
        return {"prices": sorted(action["prices"], key=lambda row: row["item_id"])}
    return action


def actions_equal(left, right):
    return canonical_action(left) == canonical_action(right)


def purchase_compatible_response(prediction, target):
    """Allow only added clicks on correctly purchased items; preserve all labels."""
    clicks = set(prediction["clicked_item_ids"])
    observed_clicks = set(target["clicked_item_ids"])
    purchases = set(target["purchased_item_ids"])
    return (set(prediction["purchased_item_ids"]) == purchases and
            observed_clicks <= clicks <= observed_clicks | purchases)
