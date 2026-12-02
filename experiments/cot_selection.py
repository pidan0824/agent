"""Select a frozen shared-context release before official STaR generation."""
import argparse
import json
from pathlib import Path

from agent_simulation.data.common import sha256
from agent_simulation.datasets.cot_selection import select_cases
from agent_simulation.evaluation.star_official import initial_plan
from agent_simulation.evaluation.star_requests import load_release
from agent_simulation.data.releases import published_directory, write_json, write_rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--release', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--config', type=Path, help='JSON policy; defaults to configs/cot_selection.json')
    p.add_argument('--per-stage', type=int, help='Override all three stage budgets')
    p.add_argument('--parent-cap', type=int)
    p.add_argument('--actor-cap', type=int)
    p.add_argument('--seed', type=int)
    args = p.parse_args()
    cases, manifest = load_release(args.release)
    if manifest.get('engine') != 'official':
        raise ValueError('Expected official shared-context release')
    selected, audit, report = select_cases(cases, per_stage=args.per_stage, seed=args.seed,
        parent_cap=args.parent_cap, actor_cap=args.actor_cap, blocked=manifest.get('capacity_blocked', []),config=args.config)
    with published_directory(args.output) as out:
        write_rows(out/'cases.jsonl', selected)
        write_rows(out/'selection.jsonl', audit)
        write_json(out/'selection-report.json', report)
        write_json(out/'selection-policy.json', report['policy'])
        write_rows(out/'blind-plan.jsonl', initial_plan([c for c in selected if c['partition']=='fit'], seed=manifest['seed']))
        manifest.update(parent_release=str(args.release.resolve()), parent_cases_sha256=manifest['cases_sha256'],
                        cases_sha256=sha256(out/'cases.jsonl'), selection=report,
                        selection_sources={name:sha256(Path(__file__).parents[1]/'agent_simulation/datasets'/name)
                                           for name in ('cot_selection.py','selection_policy.py')})
        # Heldout cases, including any existing capacity flags, are copied unchanged.
        ids = {c['case_id'] for c in selected}
        manifest['capacity_blocked'] = [i for i in manifest.get('capacity_blocked', []) if i in ids]
        write_json(out/'manifest.json', manifest)
    print(json.dumps(report, ensure_ascii=False))


if __name__ == '__main__':
    main()
