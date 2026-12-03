"""Explicit synthetic Query control scenes, separate from observed search logs."""
from agent_simulation.agents.context.requests import freeze_request
from agent_simulation.evaluation.shared_context import bind_case
from agent_simulation.data.common import require, canonical_digest


def runtime_query_cases(scenarios):
    cases = []
    seen = set()
    for index, scene in enumerate(scenarios):
        require(scene["id"] not in seen, "Duplicate runtime scenario")
        seen.add(scene["id"])
        require(scene["action"] in ("no_action", "exit"), "Expected a Query control action")
        actor = 1000000000 + index
        state = dict(profile={"user_id": actor},
            history_cutoff_exclusive=1, simulation_step=2,
            decision_time={"tick": 3, "logical_time": 30, "tick_size": 10,
                           "last_decision_time": 20,
                           "unit": "Simulation-relative index units, not elapsed duration."},
            last_search_time=20,
            short_term_memory={"search_history": [{
                "settled_step": 2, "search_time": 20, "query": scene["query"],
                "clicked_items": scene["clicked_items"],
                "purchased_items": scene["purchased_items"]}]},
            long_term_memory=[{"content": scene["progress"]}])
        case = dict(case_id="query:synthetic:" + scene["id"], role="customer", stage="query",
            actor_id=actor, source_request_id="synthetic:" + scene["id"],
            source_split="train", partition="fit", history_cutoff_exclusive=1,
            target={"action": scene["action"]}, source_input=state,
            scenario="query_wait" if scene["action"] == "no_action" else "query_exit",
            supervision_source="synthetic_runtime",
            scenario_provenance={"kind": "authored_simulation", "scenario_sha256": canonical_digest(scene),
                "label_basis": "Declared episode progress; not inferred from missing observed searches"})
        cases.append(bind_case(case, freeze_request(state, stage="query")))
    return cases
