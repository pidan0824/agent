"""One exposure-opportunity ledger shared by market policies across customers."""

from agent_simulation.platform.slate_features import attention


def initial_exposure(cycle_id="market"):
    return dict(
        market_cycle_id=cycle_id,
        exposure={},
        target_exposure={},
        exposure_budget_total=0.0,
        competitive_exposure_budget=0.0,
    )


def gap(state, sellers):
    return sum(
        abs(state["exposure"].get(s, 0.0) - state["target_exposure"].get(s, 0.0))
        for s in sellers
    )


def begin_exposure(state, sellers, count):
    """Accrue this request's equal opportunity only for candidate-eligible merchants."""
    budget = sum(attention(position) for position in range(count))
    for seller in sellers:
        state["target_exposure"][seller] = state["target_exposure"].get(
            seller, 0.0
        ) + budget / len(sellers)
    state["exposure_budget_total"] += budget
    if len(sellers) > 1:
        state["competitive_exposure_budget"] += budget
    return budget, gap(state, sellers)


def exposure_gain(state, seller, position_weight, budget):
    balance = state["exposure"].get(seller, 0.0) - state["target_exposure"][seller]
    return (abs(balance) - abs(balance + position_weight)) / budget if budget else 0.0


def add_exposure(state, seller, position_weight):
    state["exposure"][seller] = state["exposure"].get(seller, 0.0) + position_weight
