"""Present own facts, past experience and public comparisons without duplicating events."""
from collections import defaultdict
from copy import deepcopy
from agent_simulation.data.common import require
from agent_simulation.data.market.statistics import COUNTS

SCHEMA = "seller-decision-evidence-v7"
EVIDENCE_SCHEMAS = frozenset((SCHEMA, "seller-decision-evidence-v6", "seller-decision-evidence-v5"))



def runs(rows):
    """Summarize consecutive observations, breaking at a skipped record."""
    result = []
    current = None
    previous_index = -1
    for index, row in rows:
        require(index > previous_index, "Price observations must be chronological")
        previous_index = index
        if row is None:
            current = None
            continue
        price, status = row["price_raw"], row["price_status"]
        if current is None or (current["price_raw"], current["price_status"]) != (price, status):
            current = dict(price_raw=price, price_status=status, observation_range=[index, index],
                           observations=0, **dict.fromkeys(COUNTS, 0))
            result.append(current)
        current["observation_range"][1] = index
        current["observations"] += 1
        for field in COUNTS:
            current[field] += row[field]
    return result


def historical_runs(history, recent, bound):
    """Omit complete runs only where the known recent suffix covers the source records."""
    total = history["all_observations"]
    require(0 <= total["first_index"] <= total["last_index"] < bound,
            "Invalid price summary observation range")
    # Both views use the same strictly ordered per-item, per-clock observations.
    # If the recent suffix ends at the summary's latest record, matching run
    # boundaries and row counts prove coverage of the complete run.
    covered = {
        (*r["observation_range"], r["observations"], r["price_raw"], r["price_status"])
        for r in recent
    } if recent and recent[-1]["observation_range"][1] == total["last_index"] else set()
    result = []
    previous_end = -1
    for run in history["recent_observation_runs"]:
        start, end = run["first_index"], run["last_index"]
        require(total["first_index"] <= start <= end <= total["last_index"]
                and start > previous_end, "Invalid price run observation range")
        previous_end = end
        price = run["price_raw"]
        # Older saved contexts omit run status. Only a numeric quote is unambiguous.
        status = run.get("price_status", "observed" if price is not None else None)
        key = (start, end, run["observations"], price, status)
        if key not in covered:
            # A numeric price already denotes an observed quote.
            result.append({k: v for k, v in run.items()
                           if k != "price_status" or run["price_raw"] is None})
    return result


def project_seller(state, *, include_audit=True):
    """Project authorized internal state into decision evidence and optional provenance."""
    seller=state['profile']['seller_id']; cutoff=state['history_cutoff_exclusive']
    sim_end=state.get('simulation_cutoff_exclusive')
    if sim_end is None and 'simulation_state' in state:
        sim_end=state['simulation_state']['through_step_inclusive']+1
    logical=state.get('decision_time',{}).get('logical_time')
    sources={'observed':{'kind':'own_observed_facts','owner':seller,'clock':'observed_time_index','end_exclusive':cutoff},
             'public_observed':{'kind':'public_other_shop_quotes','clock':'observed_time_index','end_exclusive':cutoff}}
    if sim_end is not None:
        sources['settled']={'kind':'own_settled_facts','owner':seller,'clock':'simulation_settled_step','end_exclusive':sim_end}
        sources['public_simulation']={'kind':'public_simulation_prices','clock':'simulation_logical_time' if logical is not None else 'simulation_settled_step',
                                      'as_of':logical if logical is not None else sim_end-1}
        sources['active']={**sources['public_simulation'],'kind':'own_active_prices','owner':seller}
    audit = {'schema': SCHEMA, 'owner': seller, 'evidence': {}, 'memories': []} if include_audit else None
    facts = {}
    memories = state.get('long_term_memory', [])
    citation_refs = {}

    def add_fact(clock, item, index, row, ref):
        require(clock in ('observed_time_index', 'simulation_settled_step'), 'Unknown evidence clock')
        end = cutoff if clock == 'observed_time_index' else sim_end
        require(type(index) is int and index >= 0 and end is not None and index < end, 'Future evidence')
        require(row.get('item_id', item) == item and row.get('seller_id', seller) == seller,
                'Foreign evidence')
        key = (clock, item, index)
        value = tuple(row[k] for k in ('price_raw', 'price_status', *COUNTS))
        existing = facts.get(key)
        if existing is not None:
            require(existing[0] == value, 'Conflicting evidence for one record')
            return key, existing[1]
        facts[key] = (value, ref)
        return key, None

    def register(ref, source, path, keys=(), **extra):
        if audit is not None:
            audit['evidence'][ref] = dict(source=source, path=path, record_keys=[list(k) for k in keys],
                                          **deepcopy(extra))

    rows_by_item_clock = defaultdict(list)
    for event in state.get('short_term_memory', []):
        clock = 'observed_time_index' if 'time_index' in event else 'simulation_settled_step'
        for row in event['content']:
            index = (row.get('time_index', event.get('time_index')) if clock == 'observed_time_index'
                     else row.get('settled_step', event.get('simulation_step')))
            rows_by_item_clock[row['item_id'], clock].append((index, row))
    details={p['item_id']:p for p in state.get('product_details',[])}
    products = state['owned_products']
    owned_ids = {product['item_id'] for product in products}
    current=[]; summaries=[]; external=[]
    for n,p in enumerate(products):
        item=p['item_id'];profile=details.get(item,p)
        own=dict(item_id=item,product={k:deepcopy(v) for k,v in profile.items()
                if k in ('item_title','brand_name','category_level1_name','category_level2_name','category_level3_name')},
                last_observed_quote={'source':'observed','price_raw':p['last_observed_price_raw'],
                  'price_status':p['price_status'],'observed_at':p['last_observed_time_index']},recent=[])
        require(p['last_observed_time_index']<cutoff,'Future own quote')
        if 'business_summary' in p:
            require(p['business_summary']['observed_time_index'] < cutoff, 'Future business summary')
            own['business_summary'] = deepcopy(p['business_summary'])
        if p.get('last_valid_reference'):
            require(p['last_valid_reference']['time_index']<cutoff,'Future fallback quote')
            own['last_observed_quote']['last_valid_reference']=deepcopy(p['last_valid_reference'])
        for clock,source in [('observed_time_index','observed'),('simulation_settled_step','settled')]:
            records = sorted(rows_by_item_clock.get((item, clock), ()), key=lambda row: row[0])
            if not records: continue
            ref=f'R{n+1}:{source}'; keys=[]; kept=[]
            for index,r in records:
                key, existing_ref = add_fact(clock, item, index, r, ref)
                if existing_ref is None:
                    kept.append((index, r))
                    keys.append(key)
            own['recent'].append(dict(evidence_ref=ref,source=source,price_runs=runs(kept)))
            register(ref,source,['short_term_memory'],keys)
        active=state.get('simulation_state',{}).get('active_prices',{}).get(str(item))
        if active is not None:
            own['active_quote']=dict(source='active',price_raw=active['price_raw'])
            register(f'A{item}','active',['simulation_state','active_prices',str(item)],quote_provenance=active)
        if 'new_feedback' in p:
            own['since_previous_decision']={'source':'settled',**{k:p['new_feedback'][k] for k in COUNTS}}
        if "same_shop_activity" in p:
            own["same_shop_activity"] = deepcopy(p["same_shop_activity"])
        current.append(own)
        for field,source in [('observed_price_history','observed'),('settled_price_history','settled')]:
            h=p.get(field)
            if h is None:continue
            bound=cutoff if source=='observed' else sim_end
            clock='observed_time_index' if source=='observed' else 'simulation_settled_step'
            require(h['clock']==clock,'Price summary clock mismatch')
            require(bound is not None and h['end_exclusive']==bound
                    and h['all_observations']['last_index']<bound,'Future price summary')
            ref=f'P{n+1}:{source}'
            recent = next((r for r in own['recent'] if r['source']==source), None)
            kept_runs = historical_runs(h, recent['price_runs'] if recent else [], bound)
            valid_pairs = max(0, h['all_observations']['observations'] - h['unknown_price_observations'] - 1)
            summaries.append(dict(evidence_ref=ref,source=source,item_id=item,
               valid_quote_pairs=valid_pairs,
               valid_quote_change_rate=round(h['valid_quote_changes'] / valid_pairs, 4) if valid_pairs else None,
               observation_range=[h['all_observations']['first_index'],h['all_observations']['last_index']],
               observations=h['all_observations']['observations'],distinct_prices=h['distinct_valid_prices'],
               observed_quote_changes=h['valid_quote_changes'],unknown_price_observations=h['unknown_price_observations'],
               omitted_earlier_runs=h['omitted_earlier_runs'],runs=kept_runs,
               **({'recent_evidence_ref':recent['evidence_ref']}
                  if len(kept_runs)<len(h['recent_observation_runs']) else {})))
            register(ref,source,['owned_products',n,field],derivation={'item_id':item,'owner':seller,'end_exclusive':bound,
                       'clock':h['clock'],'policy':'incremental_observed_price_history_v1'})
        m=p.get('market_position')
        if m is None:continue
        entry={'item_id':item, 'comparison_scope': 'Other shops in the same three-level category; specifications may differ.',
               'category_ids': deepcopy(m.get('category_ids'))}
        if m.get('status'):entry['status']=m['status']
        if 'recent' in m:
            require(m['window']['end_exclusive']==cutoff,'Market cutoff mismatch')
            entry['observed_market']={'source':'public_observed','window':deepcopy(m['window']),**deepcopy(m['recent'])}
        if 'simulation' in m:
            require(sim_end is not None,'Simulation market without simulation clock')
            basis=m['simulation'].get('price_as_of')
            if basis is not None:
                require(basis['clock'] in ('simulation_logical_time','simulation_settled_step'),
                        'Unknown simulation market clock')
                expected=logical if basis['clock']=='simulation_logical_time' else sim_end-1
                require(basis['as_of']==expected,'Stale/future simulation market')
            entry['simulation_market']={'source':'public_simulation',**deepcopy(m['simulation'])}
        entry['competitors']=[]
        peers = m.get('competitor_examples', {}).get('products', [])
        entry['example_coverage'] = {'available': len(peers), 'shown': min(5, len(peers)),
                                     'scope': 'First five ranked public references; category statistics cover the full stated pool.'}
        for c in peers[:5]:
            require(c['seller_id']!=seller and c['reference_price_time_index']<cutoff,'Foreign/future public quote')
            card={k:deepcopy(v) for k,v in c.items() if k not in ('purchase_records','simulation_price')}
            card['source']='public_observed'
            card['relation']='other_shop_item'
            card['quote_recency']='recent_window' if c['reference_price_time_index']>=m['window']['start_inclusive'] else 'older_reference'
            if 'simulation_price' in c:
                require(sim_end is not None,'Simulation price without simulation clock')
                sp=c['simulation_price']
                require(sp['clock'] in ('simulation_logical_time','simulation_settled_step'),
                        'Unknown simulation quote clock')
                expected=logical if sp['clock']=='simulation_logical_time' else sim_end-1
                require(sp['as_of']==expected,'Stale/future active public price')
                card['active_quote']={'source':'public_simulation',**deepcopy(sp)}
            entry['competitors'].append(card)
        # Concrete references precede the broad category distribution.
        entry = {'item_id': item, 'competitors': entry.pop('competitors'), **entry}
        external.append(entry)
        register(f'E{n+1}','public_observed',['owned_products',n,'market_position'],
                 selection=m.get('competitor_examples',{}).get('selection'))
    from agent_simulation.agents.context.seller_references import usable_reference
    targets = [details.get(item, p) for p in products if (item := p['item_id']) in
               state.get('requested_price_item_ids', owned_ids)]
    groups = {}
    segments = state.get('retrieved_context', {}).get('history', {}).get('segments', [])
    for number, segment in enumerate(segments, 1):
        require(segment['owner_id'] == seller, 'Foreign retrieved history')
        clock, item = segment['clock'], segment['item_id']
        source = 'observed' if clock == 'observed_time_index' else 'settled'
        group = groups.setdefault((item, clock), dict(ref=f'H{number}', source=source,
                                                     runs=[], keys=[], indices=[]))
        ref = group['ref']
        rows = []
        for row_number, row in enumerate(segment['records'], 1):
            index = row['index']
            key, existing_ref = add_fact(clock, item, index, row, ref)
            if memories:
                citation_refs[number, row_number] = existing_ref or ref
            rows.append((index, row if existing_ref is None else None))
            if existing_ref is None:
                group['keys'].append(key)
        # Keep segment boundaries: gaps in retrieved history may hide other prices.
        group['runs'].extend(runs(rows))
        group['indices'].append(number - 1)
    memory_refs = {citation_refs.get((match['segment_number'], match['record_number']))
                   for memory in memories for evidence in memory.get('evidence_times', [])
                   for match in evidence.get('same_observations_in_retrieved_history', [])}
    similar = []
    for (item, clock), group in groups.items():
        if not group['runs']:
            continue
        require(item in details or item in owned_ids, 'Missing retrieved product description')
        profile = details.get(item, next((p for p in products if p['item_id'] == item), {}))
        if item not in owned_ids and group['ref'] not in memory_refs and not usable_reference(profile, targets):
            continue
        entry = dict(evidence_ref=group['ref'], source=group['source'], item_id=item,
                     relation='target_item_history' if item in state.get('requested_price_item_ids', owned_ids)
                     else 'same_shop_other_item')
        if item not in owned_ids:
            entry['product'] = {k: v for k, v in profile.items()
                                if k in ('item_title', 'brand_name', 'category_level3_name')}
        entry['price_runs'] = sorted(group['runs'], key=lambda r: r['observation_range'])
        similar.append(entry)
        path = ['retrieved_context', 'history', 'segments']
        if len(group['indices']) == 1:
            path.append(group['indices'][0])
        register(group['ref'], group['source'], path, group['keys'],
                 segment_indices=group['indices'])
    history = {'price_changes': summaries, 'similar_evidence': similar}
    for memory in memories:
        require(memory.get('owner')==f'seller:{seller}','Foreign or unattributed long-term memory')
        require(sim_end is not None and type(memory.get('simulation_step')) is int and memory['simulation_step']<sim_end,'Future long-term memory')
        require(memory.get('source_ids') and len(memory['source_ids'])==len(memory.get('evidence_times',[])), 'Uncited long-term memory')
        require(memory.get('memory_id') and isinstance(memory.get('content'),str),'Invalid long-term memory')
        generated=memory.get('generated_logical_time')
        require(generated is None or logical is not None and generated<=logical,'Future logical-time memory')
        refs=set();support=[]
        for evidence in memory['evidence_times']:
            for field,bound in [('time_index',cutoff),('settled_step',sim_end),('available_step',sim_end)]:
                require(field not in evidence or bound is not None and evidence[field]<bound,'Future memory citation')
            source_cutoff = evidence.get('historical_cutoff_exclusive', cutoff)
            require(type(source_cutoff) is int and 0 < source_cutoff <= cutoff
                    and evidence.get('time_index', -1) < source_cutoff, 'Future memory citation cutoff')
            t=evidence.get('available_logical_time')
            require(t is None or logical is not None and t<=logical,'Future citation logical time')
            matches=evidence.get('same_observations_in_retrieved_history',[])
            for match in matches:
                pos=(match['segment_number'],match['record_number'])
                require(pos in citation_refs, 'Unresolved memory history citation')
                refs.add(citation_refs[pos])
            support.append({k:v for k,v in evidence.items() if k!='same_observations_in_retrieved_history'})
        entry={k:deepcopy(memory[k]) for k in ('memory_id','content','evidence_kind')}
        entry.update(source='memory',supporting_evidence_refs=sorted(refs))
        # Non-overlapping references keep their type/time, never an expanded copy of facts.
        if any(support):entry['other_support']=support
        history.setdefault('long_term_memory',[]).append(entry)
        if audit is not None:
            audit['memories'].append({k: deepcopy(memory[k])
                                      for k in ('memory_id', 'source_ids', 'evidence_times')})
    if history.get('long_term_memory'):
        sources['memory']={'kind':'derived_memory','owner':seller,'clock':'simulation_settled_step'}
    decision={'requested_item_ids':state.get('requested_price_item_ids',[p['item_id'] for p in current]),'history_end_exclusive':cutoff}
    requested=decision['requested_item_ids']
    require(len(requested)==len(set(requested)) and set(requested)<=owned_ids,
            'Requested product missing from own decision evidence')
    for field in ('decision_time','product_batch','price_scope'):
        if field in state:decision[field]=deepcopy(state[field])
    view={'schema':SCHEMA,'seller':deepcopy(state['profile']),'decision':decision,'sources':sources,
          'current_state':{'products':current},'history':history,'external_reference':external}
    if 'observed_shop_period' in state:
        require(state['observed_shop_period']['end_exclusive']==cutoff,'Shop period cutoff mismatch')
        view['current_state']['observed_shop_period']={'source':'observed',**deepcopy(state['observed_shop_period'])}
    if 'business_report' in state:
        view['current_state']['settled_shop_period']={'source':'settled',**deepcopy(state['business_report'])}
    if 'shop_scope' in state:view['current_state']['shop_scope']=deepcopy(state['shop_scope'])
    if audit is not None:
        audit['sources'] = deepcopy(sources)
    return view,audit
