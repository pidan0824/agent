"""Prepare shared-context CoT releases using the same builders as Agent decisions."""

from contextlib import closing
from copy import deepcopy
import json

from agent_simulation.agents.context.requests import PROTOCOL, freeze_request
from agent_simulation.agents.context.shopping import context
from agent_simulation.data.catalog import Catalog, DISPLAY_PRICE_SQL
from agent_simulation.data.common import require, rows, sha256
from agent_simulation.datasets.samples.seller import seller_sample
from agent_simulation.datasets.samples.customer import sample_from_request
from agent_simulation.environment.batching import response_batches
from agent_simulation.evaluation.shared_context import bind_case, rebuild
from agent_simulation.evaluation.star_requests import request_for
from agent_simulation.inference.requests import load_tokenizer, prompt_tokens, input_token_budget


def customer_cases(catalog, args, tokenizer, sources, *, partitions=('fit', 'dev'), request_ids=None,
                   stages=('query', 'response')):
    """Load validated frozen shortlists through the production context builder."""
    from agent_simulation.datasets.customer_scenes import read_scenes
    from agent_simulation.datasets.customer_candidate_sampling import JOINT_PROTOCOLS
    for partition in partitions:
        path = args.customer / partition / 'scenes.jsonl'
        sources[str(path)] = sha256(path)
        bundles, manifest = read_scenes(path.parent, split='train')
        if manifest.get('catalog_manifest_sha256') is not None:
            require(manifest['catalog_manifest_sha256'] == sha256(catalog.directory / 'manifest.json'),
                    'Frozen shortlist catalog differs')
        sources[str(path.parent / 'manifest.json')] = sha256(path.parent / 'manifest.json')
        for bundle in bundles.values():
            if request_ids is not None and bundle['request']['session_id'] not in request_ids:
                continue
            if 'query' in stages and bundle.get('query_enabled', True):
                raw = bundle['request']
                sample, _ = sample_from_request(catalog.config.dataset, raw['session_id'], raw,
                                                stage='query', render=False)
                case = dict(case_id=f"query:{raw['session_id']}", scene_id=str(raw['session_id']),
                    role='customer', stage='query', actor_id=sample['input']['profile']['user_id'],
                    source_request_id=raw['session_id'], source_split='train', partition=partition,
                    stratum='query', target=sample['target'], source_input=sample['input'],
                    dataset_manifest_sha256=sources[str(path)])
                yield bind_case(case, freeze_request(sample['input'], stage='query'))
            for child in bundle['response_scenes'] if 'response' in stages else []:
                raw, candidate = child['request'], child['candidate']
                inp = raw['response_input']
                if manifest.get('candidate_protocol_version') in JOINT_PROTOCOLS:
                    products = deepcopy(inp['displayed_items'])
                else:
                    # Current display prices come from this request, never from a historical catalog quote.
                    exposures = rows(catalog.connection, f'''
                        SELECT o.item_id,{DISPLAY_PRICE_SQL} AS price_raw FROM ranking_observations o
                        WHERE session_id=? AND time_index=? AND source_split='train'
                    ''', [raw['session_id'], inp['history_cutoff_exclusive']])
                    prices = {r['item_id']: r['price_raw'] for r in exposures}
                    products = [{**deepcopy(p), 'price_raw': prices[p['item_id']],
                        'price_status': 'observed' if prices[p['item_id']] is not None else 'unknown',
                        'price_observed_time_index': inp['history_cutoff_exclusive'] if prices[p['item_id']] is not None else None}
                        for p in inp['displayed_items']]
                state = context(inp['profile'], inp['short_term_memory']['search_history'],
                    cutoff=inp['history_cutoff_exclusive'], history_query=inp['query'],
                    history_products=products, behavioral_summary=inp.get('behavioral_summary'))
                state.update(query=inp['query'], displayed_items=products,
                             response_action_mode=inp.get('response_action_mode', 'multi_item'))
                if 'candidate_view' in inp:
                    state['candidate_view'] = deepcopy(inp['candidate_view'])
                batches = response_batches(state, tokenizer, max_output_tokens=args.max_new_tokens, response_style="cot")
                for i, (batch, messages) in enumerate(batches):
                    ids = [p['item_id'] for p in batch['displayed_items']]
                    target = {k: [item for item in values if item in ids] for k, values in raw['response_target'].items()}
                    case_id = 'response:' + candidate['scene_id'] + (f':batch:{i+1}' if len(batches)>1 else '')
                    case = dict(case_id=case_id, scene_id=candidate['scene_id'], role='customer', stage='response',
                        actor_id=inp['profile']['user_id'], source_request_id=raw['session_id'], source_split='train',
                        partition=partition, candidate_item_ids=ids, target=target,
                        action_match_policy=getattr(args, 'response_match_policy', 'purchase_compatible') if getattr(args, 'engine', 'official') == 'official' else 'exact',
                        evaluation_protocol=candidate['protocol'],
                        source_response_target=deepcopy(candidate['source_response_target']),
                        candidate_sampling=deepcopy(candidate),
                        price_policy='Current request exposure prices for every displayed item',
                        stratum=('click_purchase' if target['clicked_item_ids'] and target['purchased_item_ids'] else
                                 'click_only' if target['clicked_item_ids'] else 'purchase_only' if target['purchased_item_ids'] else 'no_action'),
                        dataset_manifest_sha256=sources[str(path)], source_input=batch)
                    yield bind_case(case, freeze_request(batch, stage='response', messages=messages))


def prepare_shared(args):
    from agent_simulation.data.releases import read_rows, write_rows, write_json, published_directory
    tokenizer = load_tokenizer(args.tokenizer, local_files_only=True)
    cases, sources, sizes = [], {}, []
    with published_directory(args.output) as out:
        with closing(Catalog(args.catalog)) as catalog:
            cases.extend(customer_cases(catalog, args, tokenizer, sources))
            from agent_simulation.datasets.seller_selection import candidate_cases
            for name in ("manifest.json", "selected.parquet"):
                source = args.seller_pool / name
                sources[str(source)] = sha256(source)
            sellers = candidate_cases(args.seller_pool, sha256(args.catalog / "manifest.json"))
            sources[str(args.seller_evaluation)] = sha256(args.seller_evaluation)
            heldout = read_rows(args.seller_evaluation)
            require(all(c["partition"] in ("dev", "audit", "test") for c in heldout),
                    "Seller evaluation source must contain heldout cases only")
            reserved = {c["case_id"] for c in heldout}
            sellers = [c for c in sellers if c["case_id"] not in reserved] + heldout
            for raw in sellers:
                item = raw['target']['prices'][0]['item_id']
                cutoff = raw['history_cutoff_exclusive']
                sample = seller_sample(catalog, raw['actor_id'], item, cutoff)
                require(sample["target"] == raw["target"], "Seller pool target differs from catalog")
                case = deepcopy(raw)
                case.update(stage='seller', source_input=sample['input'])
                cases.append(bind_case(case, freeze_request(sample['input'], stage='seller')))
        for case in cases:
            rebuild(case)
            sizes.append({'case_id': case['case_id'], 'input_tokens': len(prompt_tokens(
                case['student_request']['messages'], [], tokenizer)),
                'conditioned_input_tokens': len(prompt_tokens(request_for(case, 'answer_conditioned')['messages'], [], tokenizer))})
        blocked = [row['case_id'] for row in sizes if row['conditioned_input_tokens'] >
                   min(args.context_limit-args.max_new_tokens, input_token_budget(args.max_new_tokens))]
        write_rows(out/'cases.jsonl', cases)
        write_rows(out/'input-comparison.jsonl', sizes)
        fit = [c for c in cases if c['partition']=='fit']
        from agent_simulation.evaluation.star_official import initial_plan, TEMPERATURE, TOP_P, COMMIT
        jobs = initial_plan(fit, seed=args.seed)
        write_rows(out/'blind-plan.jsonl', ({k:v for k,v in j.items() if k!='request'} for j in jobs))
        manifest = dict(protocol=PROTOCOL, sources=sources, cases_sha256=sha256(out/'cases.jsonl'),
            engine='official', k=1, fallback_k=1, seed=args.seed,
            temperature=TEMPERATURE,
            context_limit=args.context_limit, max_new_tokens=args.max_new_tokens, tokenizer=str(args.tokenizer),
            training_partition='fit', capacity_blocked=blocked,
            response_match_policy=args.response_match_policy,
            history_policy='public Agent context; same frozen final facts for direct and CoT',
            model_calls=0, training_steps=0)
        manifest.update(upstream_commit=COMMIT, top_p=TOP_P)
        write_json(out/'manifest.json', manifest)
        report = dict(protocol=PROTOCOL, engine='official', cases=len(cases), fit_cases=len(fit),
                      planned_blind_calls=len(jobs), capacity_blocked=blocked,
                      seller_fit=sum(c['role']=='seller' for c in fit),
                      seller_heldout=len(heldout))
        write_json(out/'report.json', report)
    print(json.dumps(report, ensure_ascii=False))
