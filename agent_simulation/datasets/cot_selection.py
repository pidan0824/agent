"""Budget CoT calls by visible information and coverage, without judging rationales.

Action labels stratify fit data only. Features come from the frozen public request.
Low-information cases remain eligible; this is a training sampler, not an eval gate.
"""

from collections import Counter, defaultdict
from copy import deepcopy
from difflib import SequenceMatcher
import hashlib
import json
import math

from agent_simulation.agents.context.customer_evidence import event_match, known, normalized, query_match
from agent_simulation.datasets.selection_policy import load_policy, apportion, cross_quotas
from agent_simulation.agents.prompts.customer import decode_input as decode_customer
from agent_simulation.agents.prompts.seller import decode_input as decode_seller
from agent_simulation.evaluation.shared_context import rebuild
from agent_simulation.agents.actions import canonical_action

VERSION = "visible-context-selection-v2"


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def describe(case, policy=None):
    policy = load_policy(policy)
    thresholds = policy['features']
    rebuild(case)
    stage = case['stage']
    content = next(m['content'] for m in case['direct_request']['messages'] if m['role'] == 'user')
    view = (decode_seller if stage == 'seller' else decode_customer)(content)
    if stage == 'seller':
        products = view['current_state']['products']
        previous = {p['item_id']: p['last_observed_quote'].get('price_raw') for p in products}
        changes = [p for p in view['history'].get('price_changes', []) if p.get('observed_quote_changes', 0)]
        references = sum(len(p.get('competitors', [])) for p in view.get('external_reference', []))
        by_item = {p['item_id']:p for p in products}
        cutoff = view['decision']['history_end_exclusive']
        close, fresh = 0, 0
        for panel in view.get('external_reference', []):
            own = by_item.get(panel['item_id'], {}).get('product', {})
            for peer in panel.get('competitors', []):
                at = peer.get('reference_price_time_index')
                price = peer.get('reference_price_raw')
                valid_quote = type(price) in (int,float) and math.isfinite(price) and price>0
                recent = valid_quote and type(at) is int and 0 < cutoff-at <= thresholds['reference_max_age']
                same_brand = known(own.get('brand_name')) and normalized(own['brand_name']) == normalized(peer.get('brand_name'))
                titles_known = known(own.get('item_title')) and known(peer.get('item_title'))
                similar_title = titles_known and SequenceMatcher(None,normalized(own['item_title']),normalized(peer['item_title'])).ratio() >= thresholds['reference_title_similarity']
                fresh += int(recent)
                close += int(recent and (same_brand or similar_title))
        observations = sum(p.get('observations',0) for p in view['history'].get('price_changes', []))
        direction = []
        for p in case['target']['prices']:
            old = previous.get(p['item_id'])
            direction.append('unknown' if old is None else 'keep' if old == p['price_raw'] else
                             'up' if p['price_raw'] > old else 'down')
        features = dict(behavior='+'.join(sorted(set(direction))), own_changes=bool(changes),
                        public_references=bool(references), fresh_references=fresh, close_fresh_references=close,
                        own_observations=observations, related_history=bool(view['history'].get('similar_evidence')))
        information = 'reference' if changes or references or features['related_history'] else 'own_history'
        tier = 'rich' if changes and close else 'usable' if changes or close or observations>=3 else 'limited'
        reasons = ['own_price_changes'] if changes else []
        if close:reasons.append('fresh_brand_or_title_reference')
        if observations>=3:reasons.append('repeated_own_quotes')
        parent = str(case['actor_id']) + ':' + ','.join(str(p['item_id']) for p in case['target']['prices'])
    else:
        events = view.get('short_term_memory', {}).get('search_history', []) + [
            e for s in view.get('retrieved_context', {}).get('history', {}).get('segments', []) for e in s.get('records', [])]
        history = 'cold' if not events else 'short' if len(events) < 3 else 'established'
        if stage == 'query':
            # Query screening must not inspect the unseen query label or response candidates.
            recent_events = sorted(events,key=lambda e:e.get('time_index',-1))[-thresholds['query_recent_events']:]
            queries = [e.get('query') for e in recent_events if e.get('query')]
            repeated = any(query_match(a,b) for i,a in enumerate(queries) for b in queries[i+1:])
            features = dict(behavior='query', history=history, repeated_topic=repeated)
            information = 'continuation' if repeated else 'history' if events else 'cold'
            tier = 'rich' if repeated else 'usable' if events else 'limited'
            reasons = ['recent_related_queries'] if repeated else ['visible_history'] if events else ['cold_start']
        else:
            products = view['displayed_items']
            signatures = {(p.get('item_title'), p.get('brand_name'), p.get('category_level3_name'),
                           p.get('price_raw')) for p in products}
            price_values = {p['price_raw'] for p in products if p.get('price_raw') is not None}
            relevant = any(event_match(e, view['query'], products) >= 2 for e in events)
            relevant = relevant or any(p.get('recorded_same_item_click') or p.get('recorded_same_item_purchase')
                                      for p in view.get('candidate_comparison', {}).get('items', []))
            action = case['target']
            behavior = ('click_purchase' if action['clicked_item_ids'] and action['purchased_item_ids'] else
                        'click_only' if action['clicked_item_ids'] else 'purchase_only' if action['purchased_item_ids'] else 'no_action')
            features = dict(behavior=behavior, history=history, related_history=relevant,
                            candidate_difference=len(signatures) > 1, price_difference=len(price_values) > 1,
                            known_titles=sum(known(p.get('item_title')) for p in products), candidates=len(products))
            information = 'history' if relevant else 'comparison' if len(signatures)>1 else 'similar_candidates'
            title_coverage = features['known_titles']/len(products) if products else 0
            contrast = len(signatures)>1 and title_coverage>=thresholds['minimum_title_coverage']
            features['title_coverage'] = title_coverage
            tier = 'rich' if relevant and contrast else 'usable' if relevant or contrast else 'limited'
            reasons = (['related_history'] if relevant else []) + (['candidate_contrast'] if contrast else [])
        parent = str(case.get('source_request_id', case['case_id']))
    # Exact public-input duplicates only. Conflicting labels are retained in the audit,
    # not resolved by majority vote or by selecting the easiest answer.
    public_key = digest([stage, case.get('action_mode'), case['direct_request']['messages']])
    scene = information if stage=='query' else features['behavior']
    if stage=='seller' and scene not in ('keep','up','down'):scene='other'
    return dict(case_id=case['case_id'], stage=stage, parent=parent, actor=str(case['actor_id']),
                scene=scene, quality=tier, quality_reasons=reasons or ['limited_visible_signals'],
                information=information, features=features, public_key=public_key,
                label_key=digest(canonical_action(case['target'])), stratum=f"{features['behavior']}:{information}:{features.get('history', 'price')}")


def select_cases(cases, *, per_stage=None, seed=None, parent_cap=None, actor_cap=None, blocked=(), config=None):
    policy=load_policy(config)
    for key,value in (('seed',seed),('parent_cap',parent_cap),('actor_cap',actor_cap)):
        if value is not None:policy[key]=value
    if per_stage is not None:
        for stage in policy['stages'].values():stage['budget']=per_stage
    policy=load_policy(policy)
    if len({c['case_id'] for c in cases})!=len(cases):raise ValueError('Duplicate case ID')
    blocked=set(blocked)
    metadata,fit,heldout=[],{},[]
    for case in cases:
        if case['partition'] not in ('fit','dev','audit','test'):raise ValueError('Unknown partition')
        if case['partition']!='fit':
            heldout.append(deepcopy(case));continue
        if case['source_split']!='train':raise ValueError('Fit cases must be Train')
        m=describe(case,policy)
        m.update(selected=False,reason='capacity' if case['case_id'] in blocked else 'budget_or_diversity_cap',
                 tie=digest([policy['seed'],case['case_id']]))
        metadata.append(m);fit[case['case_id']]=case
    seen,collisions=set(),defaultdict(set)
    for m in metadata:collisions[m['public_key']].add(m['label_key'])
    available=[]
    for m in sorted(metadata,key=lambda m:m['tie']):
        spec=policy['stages'][m['stage']]
        if m['reason']=='capacity':continue
        if spec['scenes'][m['scene']]==0 or (policy['quality_enabled'] and spec['quality'][m['quality']]==0):
            m['reason']='disabled_by_config';continue
        key=(m['public_key'],m['label_key'])
        if key in seen:m['reason']='exact_duplicate'
        else:seen.add(key);available.append(m)
    selected=[];parents=Counter();actors=Counter();strata=Counter();cells=Counter();scenes=Counter()
    quota_report={}
    def tier(m):return m['quality'] if policy['quality_enabled'] else 'all'
    def eligible(m):
        return not m['selected'] and parents[(m['stage'],m['parent'])]<policy['parent_cap'] and actors[(m['stage'],m['actor'])]<policy['actor_cap']
    def take(pool, reason):
        if not pool:return False
        m=min(pool,key=lambda m:(actors[(m['stage'],m['actor'])],strata[(m['stage'],m['stratum'])],parents[(m['stage'],m['parent'])],m['tie']))
        m.update(selected=True,reason=reason)
        selected.append(deepcopy(fit[m['case_id']]))
        parents[(m['stage'],m['parent'])]+=1;actors[(m['stage'],m['actor'])]+=1
        strata[(m['stage'],m['stratum'])]+=1;scenes[(m['stage'],m['scene'])]+=1
        cells[(m['stage'],m['scene'],tier(m))]+=1
        return True
    for stage,spec in policy['stages'].items():
        pool=[m for m in available if m['stage']==stage]
        scene_targets=apportion(spec['budget'],spec['scenes'])
        qw=spec['quality'] if policy['quality_enabled'] else {'all':1}
        quality_targets,cell_targets=cross_quotas(scene_targets,qw)
        def quality_priority(q):
            actual=sum(cells[(stage,s,q)] for s in scene_targets)
            return (actual-quality_targets[q],actual/qw[q],q)
        # Round-robin across target cells prevents a large first scene from
        # consuming every shared actor's cap before smaller scenes get a turn.
        while True:
            progress=False
            for scene in sorted(scene_targets):
                for quality in sorted(qw):
                    if cells[(stage,scene,quality)]>=cell_targets[scene][quality]:continue
                    progress=take([m for m in pool if m['scene']==scene and tier(m)==quality and eligible(m)],'quota') or progress
            if not progress:break
        if policy['shortfall']=='redistribute':
            # Preserve scene ratios first, relaxing unavailable quality cells.
            for scene in sorted(scene_targets):
                while scenes[(stage,scene)]<scene_targets[scene]:
                    choices=[m for m in pool if m['scene']==scene and eligible(m)]
                    if not choices:break
                    quality=min({tier(m) for m in choices},key=quality_priority)
                    take([m for m in choices if tier(m)==quality],'quality_backfill')
            # Only when a scene itself is exhausted may other enabled scenes fill.
            while sum(scenes[(stage,s)] for s in scene_targets)<spec['budget']:
                choices=[m for m in pool if eligible(m)]
                if not choices:break
                scene=min({m['scene'] for m in choices},key=lambda s:(scenes[(stage,s)]/spec['scenes'][s],s))
                choices=[m for m in choices if m['scene']==scene]
                quality=min({tier(m) for m in choices},key=quality_priority)
                take([m for m in choices if tier(m)==quality],'scene_backfill')
        actual={scene:scenes[(stage,scene)] for scene in scene_targets}
        quota_report[stage]=dict(budget=spec['budget'],scene_targets=scene_targets,scene_actual=actual,
            quality_targets=quality_targets,quality_actual={q:sum(cells[(stage,s,q)] for s in scene_targets) for q in qw},
            quality_targets_by_scene=cell_targets,
            quality_actual_by_scene={s:{q:cells[(stage,s,q)] for q in qw} for s in scene_targets},
            unfilled=spec['budget']-sum(actual.values()),
            substitutions=dict(Counter(m['reason'] for m in pool if m['selected'])))
    for m in metadata:
        m.pop('tie')
        m['public_input_label_conflict']=len(collisions[m['public_key']])>1
    report=dict(protocol=VERSION,policy=policy,policy_sha256=digest(policy),
        fit_before=len(fit),fit_after=len(selected),heldout_unchanged=len(heldout),
        stages=dict(Counter(c['stage'] for c in selected)),quotas=quota_report,
        reasons=dict(Counter(m['reason'] for m in metadata)),
        strata_before=dict(Counter(m['stage']+':'+m['stratum'] for m in metadata)),
        strata_after=dict(Counter(m['stage']+':'+m['stratum'] for m in metadata if m['selected'])),
        quality_before=dict(Counter(m['stage']+':'+m['quality'] for m in metadata)),
        quality_after=dict(Counter(m['stage']+':'+m['quality'] for m in metadata if m['selected'])),
        scope='Visible-information tiers are sampling proxies, not correctness or causal proof; labels only stratify action scenes; heldout unchanged')
    return sorted(selected+heldout,key=lambda c:c['case_id']),metadata,report
