"""Describe frozen visible information and identify empty decision contexts.

Action labels stratify fit data only. Features come from the frozen public request.
Information richness tiers remain diagnostic; only missing basic decision signals can exclude fit parents.
"""

from difflib import SequenceMatcher
import hashlib
import json
import math

from agent_simulation.agents.context.customer_evidence import event_match, known, normalized, query_match
from agent_simulation.datasets.selection_policy import load_policy
from agent_simulation.agents.prompts.customer import decode_input as decode_customer
from agent_simulation.agents.prompts.seller import decode_input as decode_seller
from agent_simulation.evaluation.shared_context import rebuild
from agent_simulation.agents.actions import canonical_action

VERSION = "visible-context-diagnostics-v4"


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def decision_information(stage, view):
    """Minimal public-input sufficiency, independent of labels and richness tiers."""
    semantic_keys={'query','item_title','brand_name','category','category_level1_name',
                   'category_level2_name','category_level3_name','intent','need','preference'}
    def semantic(value):
        if isinstance(value,dict):
            return any((k in semantic_keys and isinstance(v,str) and known(v)) or semantic(v)
                       for k,v in value.items())
        return isinstance(value,list) and any(semantic(v) for v in value)
    def price(value):
        return type(value) in (int,float) and math.isfinite(value) and value>0
    signals=[];missing=[]
    if stage=='query':
        sources=('short_term_memory','retrieved_context','behavioral_summary','long_term_memory')
        signals=[name for name in sources if semantic(view.get(name))]
        # Demographics or opaque item IDs alone cannot ground a specific search.
        if not signals:missing.append('missing_search_topic_evidence')
    elif stage=='response':
        if known(view.get('query')):signals.append('current_query')
        else:missing.append('missing_current_query')
        if any(semantic(p) for p in view.get('displayed_items',[])):
            signals.append('described_candidate')
        else:missing.append('missing_candidate_description')
    elif stage=='seller':
        products=view['current_state']['products']
        references={p['item_id']:p.get('competitors',[]) for p in view.get('external_reference',[])}
        for product in products:
            item=product['item_id']
            described=semantic(product.get('product',{}))
            priced=price(product.get('last_observed_quote',{}).get('price_raw')) or any(
                price(p.get('reference_price_raw')) for p in references.get(item,[]))
            if not described:missing.append('missing_product_description')
            if not priced:missing.append('missing_price_anchor')
        if products and not missing:signals.extend(['described_product','price_anchor'])
        if not products:missing.append('missing_requested_product')
    else:
        raise ValueError(f'Unknown decision stage: {stage}')
    return dict(usable=not missing,signals=signals,reasons=sorted(set(missing)))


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
            information = 'repeated_recent_topic' if repeated else 'history' if events else 'cold'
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
    if stage=='response':
        observed=case.get('source_response_target',case['target'])
        clicked,purchased=observed['clicked_item_ids'],observed['purchased_item_ids']
        scene=('multi_item' if len(set(clicked)|set(purchased))>1 else
               'click_purchase' if clicked and purchased else 'click_only' if clicked else
               'purchase_only' if purchased else 'no_action')
    if stage=='seller' and scene not in ('keep','up','down'):scene='other'
    return dict(case_id=case['case_id'], stage=stage, parent=parent, actor=str(case['actor_id']),
                scene=scene, decision_information=decision_information(stage,view),
                quality=tier, quality_reasons=reasons or ['limited_visible_signals'],
                information=information, features=features, public_key=public_key,
                label_key=digest(canonical_action(case['target'])), stratum=f"{features['behavior']}:{information}:{features.get('history', 'price')}")
