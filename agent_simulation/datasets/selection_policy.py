"""One policy and deterministic integer allocation for candidate and CoT sampling."""
from copy import deepcopy
import json
import math
from pathlib import Path

DEFAULT_PATH = Path(__file__).resolve().parents[2]/'configs/cot_selection.json'
SCENES = {'query': {'cold','history','continuation'},
          'response': {'click_only','click_purchase','purchase_only','no_action'},
          'seller': {'keep','up','down','other'}}
TIERS = {'rich','usable','limited'}


def weights(value, names):
    if not isinstance(value, dict) or set(value) != set(names):
        raise ValueError(f'Expected weights for {sorted(names)}')
    if any(type(v) not in (int,float) or not math.isfinite(v) or v < 0 for v in value.values()) or not math.isfinite(sum(value.values())) or sum(value.values())<=0:
        raise ValueError('Weights must be finite, nonnegative and have positive total')


def load_policy(value=None):
    p = deepcopy(value) if isinstance(value,dict) else json.loads(Path(value or DEFAULT_PATH).read_text())
    if set(p) != {'schema','seed','parent_cap','actor_cap','shortfall','quality_enabled','candidate_pool','features','stages'}:
        raise ValueError('Unknown or missing selection policy field')
    if p['schema'] != 'cot-selection-policy-v1' or p['shortfall'] not in ('redistribute','leave'):
        raise ValueError('Unknown selection schema or shortfall policy')
    if type(p['seed']) is not int or type(p['quality_enabled']) is not bool:
        raise ValueError('Invalid seed or quality_enabled')
    if set(p['candidate_pool']) != {'seller_budget'} or type(p['candidate_pool']['seller_budget']) is not int or p['candidate_pool']['seller_budget']<0:
        raise ValueError('Invalid Seller candidate budget')
    for key in ('parent_cap','actor_cap'):
        if type(p[key]) is not int or p[key]<1:raise ValueError(f'{key} must be positive integer')
    f=p['features']
    if set(f)!={'query_recent_events','minimum_title_coverage','reference_max_age','reference_title_similarity'}:
        raise ValueError('Unknown or missing feature parameter')
    for key in ('query_recent_events','reference_max_age'):
        if type(f[key]) is not int or f[key]<1:raise ValueError(f'{key} must be positive integer')
    for key in ('minimum_title_coverage','reference_title_similarity'):
        if type(f[key]) not in (int,float) or not math.isfinite(f[key]) or not 0<=f[key]<=1:
            raise ValueError(f'{key} must be between 0 and 1')
    if set(p['stages']) != set(SCENES):raise ValueError('Expected all three stages')
    for stage,s in p['stages'].items():
        if set(s)!={'budget','scenes','quality'} or type(s['budget']) is not int or s['budget']<0:
            raise ValueError('Invalid stage fields or budget')
        weights(s['scenes'],SCENES[stage]);weights(s['quality'],TIERS)
    return p


def apportion(total, shares):
    """Largest remainders; zero-weight cells receive no slots, including backfill."""
    weights(shares,shares)
    if type(total) is not int or total<0:raise ValueError('Invalid allocation total')
    scale=sum(shares.values())
    exact={k:total*v/scale for k,v in shares.items()}
    result={k:math.floor(v) for k,v in exact.items()}
    order=sorted((k for k in shares if shares[k]>0),key=lambda k:(-(exact[k]-result[k]),k))
    for k in order[:total-sum(result.values())]:result[k]+=1
    return result


def capped_allocation(total, shares, capacities, *, redistribute=True):
    desired=apportion(total,shares)
    result={k:min(desired[k],capacities.get(k,0)) for k in shares}
    if redistribute:
        remaining=total-sum(result.values())
        while remaining:
            active={k:v for k,v in shares.items() if v>0 and result[k]<capacities.get(k,0)}
            if not active:break
            extra=apportion(remaining,active)
            added=0
            for k,n in extra.items():
                take=min(n,capacities[k]-result[k]);result[k]+=take;added+=take
            remaining-=added
            if not added:break
    return desired,result


def cross_quotas(rows, column_shares):
    """Integer scene/quality table preserving both requested margins.

    Rounding each small scene independently would turn four one-row scenes
    with 50/35/15 quality weights into four rich rows.
    """
    total=sum(rows.values())
    columns=apportion(total,column_shares)
    exact={s:{q:(n*columns[q]/total if total else 0) for q in columns} for s,n in rows.items()}
    table={s:{q:math.floor(v) for q,v in cells.items()} for s,cells in exact.items()}
    row_left={s:rows[s]-sum(table[s].values()) for s in rows}
    col_left={q:columns[q]-sum(table[s][q] for s in rows) for q in columns}
    while sum(row_left.values()):
        s,q=max(((s,q) for s in rows for q in columns if row_left[s]>0 and col_left[q]>0),
                key=lambda pair:(exact[pair[0]][pair[1]]-table[pair[0]][pair[1]],pair))
        table[s][q]+=1;row_left[s]-=1;col_left[q]-=1
    return columns,table
