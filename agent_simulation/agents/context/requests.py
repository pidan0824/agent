"""Freeze one decision input; vary only action/justification output requirements."""

from copy import deepcopy
import hashlib
import json

from agent_simulation.agents.decisions import action_output
from agent_simulation.agents.schemas import validate_arguments

PROTOCOL = 'shared-decision-context-v1'


def context_digest(messages):
    facts = [m for m in messages if m['role'] == 'user']
    return hashlib.sha256(json.dumps(facts, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def evidence_references(messages, stage):
    """References identify visible blocks, never a separate teacher evidence pool."""
    from agent_simulation.agents.prompts.customer import decode_input as customer_decode
    from agent_simulation.agents.prompts.seller import decode_input as seller_decode
    text = next(m['content'] for m in messages if m['role'] == 'user')
    value = (seller_decode if stage == 'seller' else customer_decode)(text)
    refs = set(value)
    if stage == 'seller':
        def visit(node):
            if isinstance(node, dict):
                if 'evidence_ref' in node:
                    refs.add(node['evidence_ref'])
                for child in node.values():
                    visit(child)
            elif isinstance(node, list):
                for child in node:
                    visit(child)
        visit(value)
    else:
        refs.update(f'short_term_memory/search_history/{i}' for i, _ in enumerate(
            value.get('short_term_memory', {}).get('search_history', [])))
        refs.update(f'retrieved_context/history/segments/{i}' for i, _ in enumerate(
            value.get('retrieved_context', {}).get('history', {}).get('segments', [])))
        if value.get('short_term_memory', {}).get('query_trace'):
            refs.add('short_term_memory/query_trace')
        refs.update(f'item:{p["item_id"]}' for p in value.get('displayed_items', []))
    return sorted(refs)


def with_rationale(request, stage):
    """Decorate an already budgeted action request without reselecting any facts."""
    from agent_simulation.agents.prompts.instructions import (
        TABLE_NOTE, HISTORY_NOTE, TITLE_NOTE, MEMORY_NOTE, SELLER_EVIDENCE_NOTE,
    )
    result = deepcopy(request)
    action = result['final_schema']
    refs = {'type': 'string', 'enum': evidence_references(result['messages'], stage)}
    text = {'type': 'string', 'minLength': 1}
    if stage == 'seller':
        properties = {'evidence': {'type': 'array', 'minItems': 1,
            'items': {'type': 'object', 'properties': {'reference': refs, 'statement': text},
                      'required': ['reference', 'statement'], 'additionalProperties': False}},
            'hypothesis': text, 'uncertainty': text}
    else:
        properties = {key: text for key in ('stimulus', 'knowledge', 'evaluation')}
        properties['knowledge'] = {'type': 'string'}
        properties['evidence_refs'] = {'type': 'object',
            'properties': {key: {'type': 'array', 'items': refs} for key in properties},
            'required': list(properties), 'additionalProperties': False}
    rationale = {'type': 'object', 'properties': properties,
                 'required': list(properties), 'additionalProperties': False}
    result['final_schema'] = {'type': 'object', 'properties': {'rationale': rationale, 'action': action},
                             'required': ['rationale', 'action'], 'additionalProperties': False}
    system = result['messages'][0]['content'].partition('\nOutput\n')[0]
    content = result['messages'][1]['content']
    visible = json.loads(content)
    memories = visible.get("history", {}).get("long_term_memory") if stage == "seller" else visible.get("long_term_memory")
    notes = [MEMORY_NOTE] if memories else []
    for marker, note in (('"$table"', TABLE_NOTE), ('"history_encoding"', HISTORY_NOTE), ('"title_ref"', TITLE_NOTE)):
        if marker in content:
            notes.append(note)
    if stage == 'seller':
        notes.append(SELLER_EVIDENCE_NOTE)
    from agent_simulation.agents.prompts.rationale import instructions
    control_actions = stage == 'query' and any(
        'action' in schema.get('properties', {}) for schema in action.get('anyOf', [action]))
    result['messages'][0]['content'] = system + '\n' + ' '.join(notes) + '\nOutput\n' + instructions(
        stage, control_actions=control_actions)
    if request.get("action_mode") == "single_item":
        result["messages"][0]["content"] += " 点击与购买合计最多选择一个不同商品，两组都可为空。"
    result['rationale_protocol'] = PROTOCOL
    return result


def freeze_request(state, *, stage, messages=None, style='direct'):
    """Same entry for runtime, frozen scenes, action SFT and CoT generation."""
    from agent_simulation.agents.context import customer_decision_messages, seller_decision_messages, pricing_messages
    if messages is None:
        if stage == 'seller':
            render = seller_decision_messages if state.get('seller_task') == 'pricing' else pricing_messages
            messages = render(state)
        else:
            messages = customer_decision_messages(state, response=stage == 'response')
    schemas = action_output(stage,
        allow_control_actions=stage == 'query' and 'decision_time' in state,
        displayed_ids=[p['item_id'] for p in state.get('displayed_items', [])],
        price_ids=state.get('requested_price_item_ids'),
        allow_unknown_prices=stage == 'seller' and state.get('seller_task') == 'pricing',
        response_action_mode=state.get('response_action_mode', 'multi_item'))['final_schemas']
    action = schemas[0] if len(schemas) == 1 else {'anyOf': schemas}
    request = {'messages': deepcopy(messages), 'tools': [], 'final_schema': action,
               'context_protocol': PROTOCOL, 'context_sha256': context_digest(messages),
               'action_mode': state.get('response_action_mode', 'multi_item') if stage == 'response' else stage}
    if style == 'cot':
        return with_rationale(request, stage)
    if style != 'direct':
        raise ValueError('Unknown response style')
    return request


def action_from_output(value, request):
    validate_arguments(value, request['final_schema'])
    return value['action'] if request.get('rationale_protocol') == PROTOCOL else value
