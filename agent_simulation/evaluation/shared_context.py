"""Frozen requests from the public Agent context, with no teacher-only fact builder."""

from copy import deepcopy

from agent_simulation.agents.context.requests import context_digest, with_rationale


def bind_case(case, direct_request):
    result = {**case, 'direct_request': deepcopy(direct_request),
              'student_request': with_rationale(direct_request, case['stage'])}
    result['context_sha256'] = context_digest(direct_request['messages'])
    result['action_mode'] = direct_request['action_mode']
    from agent_simulation.evaluation.star_requests import freeze_condition
    return freeze_condition(result)


def rebuild(case):
    from agent_simulation.evaluation.star_requests import validate_case
    validate_case(case)


def check_output(case, record):
    from agent_simulation.evaluation.star_requests import record_prompt_matches
    from agent_simulation.evaluation.star_claims import leakage_hits
    reasons, valid, exact, cited = [], False, False, False
    from agent_simulation.evaluation.star_requests import validate_case, parse_answer
    validate_case(case)
    value, error = parse_answer(case, record)
    if error:
        reasons.append(error)
    else:
        valid = True
        from agent_simulation.agents.actions import actions_equal
        exact = actions_equal(value['action'], case['target'])
        if not exact:
            reasons.append('observed_action_mismatch')
        rationale = value['rationale']
        reasons.extend(leakage_hits(rationale))
        cited = bool(rationale['evidence']) if case['role'] == 'seller' else any(rationale['evidence_refs'].values())
        if not cited:
            reasons.append('no_evidence_reference')
        if record.get('semantic_review', {}).get('verdict') == 'fail':
            reasons.append('semantic_review_failed')
    return {'accepted': not reasons, 'valid_format': valid, 'exact_action': exact,
            'has_cited_evidence': cited,
            'evidence': {'accepted': valid and not any(r != 'observed_action_mismatch' for r in reasons)},
            'reasons': sorted(set(reasons)),
            'semantic_status': record.get('semantic_review', {}).get('verdict', 'not_reviewed')}
