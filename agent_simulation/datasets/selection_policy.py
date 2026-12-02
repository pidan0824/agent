"""Scene coverage and lightweight visible-information selection policy."""
from copy import deepcopy
import json
import math
from pathlib import Path

DEFAULT_PATH = Path(__file__).resolve().parents[2] / 'configs/cot_selection.json'
STAGES = {'query', 'response', 'seller'}
FEATURES = {'query_recent_events', 'minimum_title_coverage', 'reference_max_age', 'reference_title_similarity'}


def load_policy(value=None):
    p = deepcopy(value) if isinstance(value, dict) else json.loads(Path(value or DEFAULT_PATH).read_text())
    fields = {'schema', 'seed', 'time_intervals_inclusive', 'fit_budget', 'evaluation_budget',
              'scene_minimum', 'decision_information_filter', 'features'}
    if set(p) != fields or p['schema'] != 'cot-selection-policy-v3':
        raise ValueError('Expected current temporal population sampling policy; old quota configs are unsupported')
    if type(p['seed']) is not int:
        raise ValueError('seed must be an integer')
    intervals = p['time_intervals_inclusive']
    if set(intervals) != {'fit', 'dev', 'audit'}:
        raise ValueError('Expected fit/dev/audit intervals')
    last = None
    for name in ('fit', 'dev', 'audit'):
        bounds = intervals[name]
        if not isinstance(bounds, list) or len(bounds) != 2 or any(type(x) is not int for x in bounds):
            raise ValueError('Time bounds must be inclusive integer pairs')
        lo, hi = bounds
        if lo < 1 or lo > hi or last is not None and lo != last + 1:
            raise ValueError('Time intervals must be ordered, contiguous and disjoint')
        last = hi
    if set(p['evaluation_budget']) != {'dev', 'audit'}:
        raise ValueError('Expected independent dev/audit budgets')
    for spec in [p['fit_budget'], *p['evaluation_budget'].values()]:
        if set(spec) != STAGES or any(type(n) is not int or n < 1 for n in spec.values()):
            raise ValueError('Each stage needs a positive parent budget')
    scenes={'query':set(),'response':{'no_action','click_only','purchase_only','click_purchase','multi_item'},
            'seller':{'keep','up','down'}}
    if not isinstance(p['scene_minimum'],dict) or set(p['scene_minimum']) != STAGES:
        raise ValueError('Expected per-stage scene minimums')
    for stage,minimum in p['scene_minimum'].items():
        if (not isinstance(minimum,dict) or set(minimum)-scenes[stage] or
            any(type(n) is not int or n<0 for n in minimum.values()) or sum(minimum.values())>p['fit_budget'][stage]):
            raise ValueError('Invalid scene minimums or scene total exceeds fit budget')
    if type(p['decision_information_filter']) is not bool:
        raise ValueError('decision_information_filter must be boolean')
    f = p['features']
    if set(f) != FEATURES:
        raise ValueError('Unknown or missing diagnostic feature')
    for key in ('query_recent_events', 'reference_max_age'):
        if type(f[key]) is not int or f[key] < 1:
            raise ValueError('Invalid diagnostic history window')
    for key in ('minimum_title_coverage', 'reference_title_similarity'):
        if type(f[key]) not in (int, float) or not math.isfinite(f[key]) or not 0 <= f[key] <= 1:
            raise ValueError('Invalid diagnostic threshold')
    return p
