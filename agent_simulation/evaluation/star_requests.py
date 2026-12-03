"""Frozen STaR requests and input contracts, independent of generation engines."""
from copy import deepcopy
import json
from jsonschema import Draft202012Validator, SchemaError
from agent_simulation.agents.context.requests import PROTOCOL as SHARED_VERSION, context_digest
from agent_simulation.agents.schemas import strict_json, validate_arguments, ArgumentValidationError
from agent_simulation.data.common import require, canonical_digest as digest
from agent_simulation.data.releases import read_rows
from agent_simulation.data.common import sha256
from pathlib import Path

LEGACY_VERSION = "star-curation-v1"
FINITE_VERSION = "star-curation-v2"
VERSION = "star-curation-v3"

def encoded(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)

def freeze_condition(case):
    """Store only the private appendix; the public request is already frozen."""
    from agent_simulation.agents.actions import canonical_action
    if 'conditioned_appendix' not in case:
        request = request_for(case, 'answer_conditioned')
        case['conditioned_appendix'] = {
            'message': deepcopy(request['messages'][-1]),
            'target_sha256': digest(canonical_action(case['target'])),
        }
    return case


def record_prompt_matches(case, record):
    """Records must match the complete frozen request; no legacy prompt repair."""
    return record['messages'][:-1] == request_for(case, record['generation_mode'])['messages']


def request_for(case, mode):
    require(mode in ("blind", "answer_conditioned"), "Unknown generation mode")
    request = deepcopy(case["student_request"])
    if mode == "answer_conditioned" and 'conditioned_appendix' in case:
        from agent_simulation.agents.actions import canonical_action
        appendix = case['conditioned_appendix']
        require(appendix['target_sha256'] == digest(canonical_action(case['target'])), 'Frozen condition target changed')
        request['messages'].append(deepcopy(appendix['message']))
        return request
    if mode == "answer_conditioned" and request.get("rationale_protocol") in (
        FINITE_VERSION,
        VERSION,
    ):
        from agent_simulation.evaluation.star_claims import conditioned_appendix

        request["messages"].append(
            {
                "role": "user",
                "content": conditioned_appendix(encoded(case["target"]), case["role"]),
            }
        )
    elif mode == "answer_conditioned" and request.get("rationale_protocol") == SHARED_VERSION:
        from agent_simulation.agents.prompts.rationale import conditioned_instruction
        request["messages"].append({"role": "user", "content": conditioned_instruction(
            encoded(case["target"]), case.get("stage", "response" if case["role"] == "customer" else "seller"),
            supervision_source=case.get("supervision_source", "observed_log"))})
    elif mode == "answer_conditioned":
        request["messages"].append(
            {
                "role": "user",
                "content": "教师私有动作条件："
                + encoded(case["target"])
                + "。先评估证据再解释；action保持此值，正文不提本条条件，证据不足可直接说明。",
            }
        )
    return request



class STaRContractError(ValueError):
    """Invalid configuration or saved inputs; never a model-quality rejection."""


def contract_error(case, detail, record=None):
    record = record or {}
    return STaRContractError(f"case={case.get('case_id', '<unknown>')} "
        f"mode={record.get('generation_mode', 'preflight')} "
        f"task={record.get('task_id', '<unassigned>')}: {detail}")


def validate_case(case):
    """Validate the whole release before spending any generation calls."""
    try:
        request = case['student_request']
        require(isinstance(request['messages'], list) and request['messages'], 'Missing frozen messages')
        for message in request['messages']:
            require(message['role'] in ('system', 'user') and isinstance(message['content'], str),
                    'Invalid frozen message')
        schema = request['final_schema']
        Draft202012Validator.check_schema(schema)
        validate_arguments(case['target'], schema['properties']['action'])
        policy = case.get('action_match_policy', 'exact')
        require(policy in ('exact', 'purchase_compatible'), 'Unknown action match policy')
        require(policy == 'exact' or case['role'] == 'customer' and case.get('stage', 'response') == 'response',
                'Purchase compatibility is Response-only')
        if 'direct_request' in case:
            direct = case['direct_request']
            require(context_digest(direct['messages']) == case['context_sha256'], 'Frozen facts changed')
            require(context_digest(request['messages']) == case['context_sha256'], 'Teacher facts differ')
            validate_arguments(case['target'], direct['final_schema'])
        if 'conditioned_appendix' in case:
            appendix = case['conditioned_appendix']['message']
            require(appendix['role'] == 'user' and isinstance(appendix['content'], str), 'Invalid frozen condition')
            request_for(case, 'answer_conditioned')
    except (KeyError, TypeError, ValueError, SchemaError) as error:
        raise contract_error(case, str(error)) from error


def parse_answer(case, record):
    """Check transcript integrity, then isolate only model-output rejections."""
    try:
        require(record_prompt_matches(case, record), 'Prompt mismatch')
        reply = record['messages'][-1]
    except (KeyError, TypeError, ValueError, IndexError) as error:
        raise contract_error(case, str(error), record) from error
    if record.get('generation_error'):
        return None, 'incomplete_generation: ' + str(record['generation_error'])
    if not isinstance(reply, dict) or reply.get('role') != 'assistant' or reply.get('tool_calls'):
        return None, 'invalid_final_message'
    content = reply.get('content')
    if not isinstance(content, str):
        return None, 'invalid_final_content'
    try:
        value = strict_json(content)
    except ValueError as error:
        return None, 'invalid_model_output: ' + str(error)
    try:
        validate_arguments(value, case['student_request']['final_schema'])
    except ArgumentValidationError as error:
        return None, 'invalid_model_output: ' + str(error)
    return value, None


def load_release(directory):
    directory = Path(directory)
    manifest = json.loads((directory / 'manifest.json').read_text())
    require(manifest['protocol'] == SHARED_VERSION and manifest.get('engine') == 'official',
            'Only current shared-context official releases are supported; prepare a new release')
    require(sha256(directory / 'cases.jsonl') == manifest['cases_sha256'], 'Frozen cases hash changed')
    cases = read_rows(directory / 'cases.jsonl')
    require(len({c['case_id'] for c in cases}) == len(cases), 'Repeated case ID')
    for case in cases:
        validate_case(case)
        require(case['student_request'].get('rationale_protocol') == SHARED_VERSION and
                'conditioned_appendix' in case, 'Release needs frozen current requests; prepare a new release')
    return cases, manifest
