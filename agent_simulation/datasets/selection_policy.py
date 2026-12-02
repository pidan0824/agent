"""Temporal sampling policy; visible-information tiers are diagnostics only."""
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
              'coverage_fractions', 'default_coverage_fraction', 'features'}
    if set(p) != fields or p['schema'] != 'cot-selection-policy-v2':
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
    fractions = p['coverage_fractions']
    if (not isinstance(fractions, list) or not fractions or
        any(type(f) not in (int, float) or not math.isfinite(f) or not 0 <= f < 1 for f in fractions) or
        len(set(fractions)) != len(fractions) or 0 not in fractions):
        raise ValueError('Coverage fractions must be unique finite values in [0,1), including the natural control 0')
    if p['default_coverage_fraction'] not in fractions:
        raise ValueError('Default coverage must be one of the prespecified variants')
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


def variant_name(fraction):
    return 'natural' if fraction == 0 else 'coverage-' + format(fraction, '.12g').replace('.', 'p')


def coverage_slots(budget, fraction):
    # Round half up; the count scales with the total budget rather than with a fixed scene quota.
    return math.floor(budget * fraction + 0.5)
