"""Compare matched individual-only and joint-fidelity GRPO runs."""
import argparse
import json
from pathlib import Path
from agent_simulation.data.common import require,canonical_digest,write_json_atomic


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def tokens_digest(path,limit=None):
    values=rows(path)
    return canonical_digest([(r["case_id"],r["token_ids"]) for r in (values[:limit] if limit else values)])


def compare_role(root,role):
    paths={arm:root/role/arm for arm in ["individual","joint"]}
    reports={};configs={};designs={};reward_ids={}
    for arm,path in paths.items():
        require(json.loads((path/"status.json").read_text())==dict(status="complete",steps=40),
                f"Run incomplete: {path}")
        reports[arm]=json.loads((path/"report.json").read_text())
        configs[arm]=json.loads((path/"run_config.json").read_text())
        designs[arm]=json.loads((path/"design.json").read_text())
        reward_ids[arm]={k:v for k,v in json.loads((path/"reward_identity.json").read_text()).items() if k!="individual_weight"}
    require(configs["individual"]["identity"]==configs["joint"]["identity"],"Initial model or training data differ")
    options=[{k:v for k,v in configs[a]["options"].items() if k not in ["output","individual_weight"]}
             for a in paths]
    require(options[0]==options[1],"Training settings differ beyond reward mixture")
    require(reward_ids["individual"]==reward_ids["joint"],"Reward implementation or distribution specification differs")
    frozen_designs=[{k:v for k,v in designs[a].items() if k!="individual_weight"} for a in paths]
    require(frozen_designs[0]==frozen_designs[1],"Frozen cohorts, evaluation data or experiment design differ")
    weights={a:configs[a]["options"]["individual_weight"] for a in paths}
    require(weights==dict(individual=1.,joint=.5),"Unexpected reward mixture")
    before_same=all(tokens_digest(paths["individual"]/f"step-0-{part}-{decoding}.jsonl")==
                    tokens_digest(paths["joint"]/f"step-0-{part}-{decoding}.jsonl")
                    for part in ["fit","dev"] for decoding in ["greedy","sample"])
    first_rollout_same=tokens_digest(paths["individual"]/"rollouts.jsonl",32)==tokens_digest(paths["joint"]/"rollouts.jsonl",32)
    require(before_same and first_rollout_same,"Initial seeded generations differ; inspect the comparison")
    table=[]
    for step in [0,20,40]:
        for decoding in ["greedy","sample"]:
            for part in ["fit","dev"]:
                for arm in paths:
                    report=reports[arm]["before"] if step==0 else reports[arm]["checkpoints"][str(step)]
                    metrics=report[decoding][part]
                    table.append(dict(step=step,decoding=decoding,partition=part,arm=arm,
                        samples=metrics["samples"],cases=metrics["cases"],
                        individual=metrics["individual_mean"],distance=metrics["population_objective"]["distance"],
                        valid_rate=metrics["valid_rate"],contract_valid_rate=metrics["contract_valid_rate"],eos_rate=metrics["eos_rate"],
                        normalized_outputs=sum(bool(r["normalizations"]) for r in rows(
                            paths[arm]/f"step-{step}-{part}-{decoding}.jsonl"))))
    diagnostics={}
    for arm,path in paths.items():
        cohorts=rows(path/"cohorts.jsonl")
        r=rows(path/"rollouts.jsonl")
        diagnostics[arm]=dict(rollouts=len(r),cohorts=len(cohorts),
            unavailable_cohorts=sum(not c["population_available"] for c in cohorts),
            population_nonzero_groups=sum(c["population_nonzero_groups"] for c in cohorts),
            individual_nonzero_groups=sum(c["individual_nonzero_groups"] for c in cohorts),
            total_groups=len(cohorts)*len(designs[arm]["train_ids"]),
            max_adapter_parameter_delta=reports[arm]["max_adapter_parameter_delta"],
            frozen_reference_verified=reports[arm]["frozen_sft_reference_verified"])
    return dict(role=role,matched_settings=True,matched_initial_generations=before_same,
                matched_first_rollout=first_rollout_same,weights=weights,table=table,diagnostics=diagnostics)


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument("--runs",type=Path,required=True)
    parser.add_argument("--role",choices=["customer","seller","both"],default="both")
    args=parser.parse_args()
    roles=["customer","seller"] if args.role=="both" else [args.role]
    report={role:compare_role(args.runs,role) for role in roles}
    write_json_atomic(args.runs/(args.role+"-comparison.json"),report)
    for role,result in report.items():
        print(role,json.dumps(result["diagnostics"]))
        for row in result["table"]:
            if row["decoding"]=="greedy":
                print(json.dumps(row))
if __name__=="__main__":
    main()
