"""Small, explicit TRL GRPO experiment on frozen Customer/Seller decisions."""
import argparse
from collections import defaultdict
import importlib.metadata
import json
from pathlib import Path
from types import SimpleNamespace
import traceback

import numpy as np
import torch
from agent_simulation.data.common import require, sha256, canonical_digest
from agent_simulation.logs import write_report
from agent_simulation.inference.requests import load_tokenizer, prompt_tokens
from agent_simulation.inference.local.checkpoints import adapter_training_identity
from agent_simulation.training.realism_rewards import (
    score, intent_scores, CohortCalibration, cohort_report, direction,
)


def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def scene(case):
    if case["stage"] == "seller":
        item = case["target"]["prices"][0]
        return {-1:"down", 0:"keep", 1:"up"}[direction(item["price_raw"], case["previous_prices"][str(item["item_id"])])]
    target = case["target"]
    if target["purchased_item_ids"]:
        return "purchase"
    return "multi_item" if len(target["clicked_item_ids"]) > 1 else ("click_only" if target["clicked_item_ids"] else "no_action")


def select_cases(rows, role):
    stage = "response" if role == "customer" else "seller"
    quotas = {"no_action":2, "purchase":2, "multi_item":2, "click_only":2} if role == "customer" else {"keep":4,"up":2,"down":2}
    selected = []
    for name, count in quotas.items():
        pool = sorted([c for c in rows if c["stage"] == stage and scene(c) == name],
                      key=lambda c: canonical_digest(["grpo-pilot-v1", c["case_id"]]))
        require(len(pool) >= count, f"Not enough {stage}/{name} pilot cases")
        selected.extend(pool[:count])
    return selected


def generate(model, tokenizer, cases, count, args, phase, intents):
    """Same seeded stochastic evaluation before/after; complete public prompt only."""
    from transformers import set_seed
    model.eval()
    rows = []
    for index, case in enumerate(cases):
        set_seed(args.seed + index)
        ids = prompt_tokens(case["student_request"]["messages"], [], tokenizer)
        require(len(ids) + args.max_new_tokens <= 32768, "Prompt would overflow; no silent truncation")
        inputs = torch.tensor([ids] * count, device="cuda")
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            outputs = model.generate(input_ids=inputs, attention_mask=torch.ones_like(inputs),
                max_new_tokens=args.max_new_tokens, do_sample=True, temperature=args.temperature,
                top_p=1., top_k=0, use_cache=True, pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id, disable_compile=True)
        for seq in outputs[:, len(ids):].tolist():
            text = tokenizer.decode(seq, skip_special_tokens=True)
            result = score(case, text, intent=intents.get(case["case_id"]), population_weight=0)
            rows.append(dict(case_id=case["case_id"], phase=phase, text=text,
                             eos=tokenizer.eos_token_id in seq, **result))
        print(json.dumps(dict(phase=phase, done=index+1, total=len(cases)), ensure_ascii=False), flush=True)
    return rows


def train(args):
    from datasets import Dataset
    from peft import PeftModel, get_peft_model_state_dict
    from transformers import set_seed
    from trl import GRPOConfig, GRPOTrainer
    from agent_simulation.training.run import load_base_model

    require(importlib.metadata.version("trl") == "0.29.1", "This entry is tested with TRL0.29.1")
    require(not args.output.exists(), "Use a new output directory")
    require(torch.cuda.device_count() == 1, "Expose only the explicitly reserved GPU")
    fit = select_cases(read_rows(args.fit), args.role)
    dev = select_cases(read_rows(args.dev), args.role)
    require(all(c["partition"]=="fit" and c["source_split"]=="train" for c in fit), "Training cases must be fit/train")
    require(all(c["partition"]=="dev" for c in dev), "Evaluation cases must be dev")
    require(not {c["case_id"] for c in fit} & {c["case_id"] for c in dev}, "Fit/dev overlap")
    require(not {canonical_digest(c["student_request"]["messages"]) for c in fit} &
            {canonical_digest(c["student_request"]["messages"]) for c in dev}, "Fit/dev prompt overlap")
    source = adapter_training_identity(args.init_adapter, args.role)
    initial_config = json.loads((args.init_adapter.parent/"run_config.json").read_text())
    previous_sft = read_rows(initial_config["options"]["input"])
    previous_ids = {(r["stage"], str(r["source_request_id"])) for r in previous_sft}
    require(not {(c["stage"],str(c["source_request_id"])) for c in fit} & previous_ids,
            "Use fit cases not seen by the starting SFT adapter; memorized groups may have zero advantage")
    require(source["base_config_sha256"] == sha256(args.model/"config.json"), "Base config differs from SFT")
    from agent_simulation.training.trajectory import base_weight_digest, adapter_digest
    require(source["base_weight_sha256"] == base_weight_digest(args.model), "Base weights differ from SFT")
    args.output.mkdir(parents=True)
    identity = {key: source[key] for key in ("role", "model", "base_config_sha256",
                                             "base_weight_sha256", "tokenizer_sha256")}
    identity.update(format="grpo-frozen-context-v1", mode="grpo", response_style="cot",
                    initial_adapter_sha256=adapter_digest(args.init_adapter),
                    input_sha256=sha256(args.fit), selected_case_ids=[c["case_id"] for c in fit],
                    records=len(fit), reward_protocol="observed-realism-v2", source_split="train")
    write_report(args.output/"run_config.json", dict(identity=identity, options={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}))
    tokenizer = load_tokenizer(str(args.model), local_files_only=True)
    tokenizer.padding_side = "left"
    for case in fit+dev:
        require(len(prompt_tokens(case["student_request"]["messages"], [], tokenizer)) + args.max_new_tokens <= 32768,
                f"Input capacity exceeded: {case['case_id']}")
    intents = intent_scores(fit+dev)
    write_report(args.output/"design.json", dict(
        train_ids=[c["case_id"] for c in fit], dev_ids=[c["case_id"] for c in dev],
        fit_sha256=sha256(args.fit), dev_sha256=sha256(args.dev),
        trainer="huggingface/trl0.29.1 GRPOTrainer", grouped_generations=4,
        sampling="Fixed scene-balanced pilot cohorts; not representative natural population",
        intent="Independent weak BGE query/title match; neutral0.5 for no action; no CoT prose reward",
        population="Frozen initial-policy cohort; candidate-specific replacement MSE gain",
        weights=dict(population=args.population_weight,intent=args.intent_weight),
        scope="New fit cases absent from starting SFT; dev cases excluded from rewards/updates"))
    set_seed(args.seed)
    model = load_base_model(SimpleNamespace(model=args.model,dtype="bfloat16"))
    model = PeftModel.from_pretrained(model, args.init_adapter, is_trainable=True, local_files_only=True).to("cuda")
    before = {}
    for partition, cases, count in [("fit",fit,4),("dev",dev,2)]:
        if args.baseline_evaluation:
            saved = json.loads((args.baseline_evaluation/"run_config.json").read_text())
            require(saved["identity"]["initial_adapter_sha256"] == identity["initial_adapter_sha256"],
                    "Cached baseline is from a different starting adapter")
            require(all(saved["options"][k] == vars(args)[k] for k in ("seed","temperature","max_new_tokens")),
                    "Cached baseline generation settings differ")
            design = json.loads((args.baseline_evaluation/"design.json").read_text())
            require(design[partition+"_ids" if partition=="dev" else "train_ids"] == [c["case_id"] for c in cases]
                    and design[partition+"_sha256"] == sha256(args.fit if partition=="fit" else args.dev),
                    "Cached baseline cohort or frozen input changed")
            by_case = {c["case_id"]:c for c in cases}
            before[partition] = [{**row, **score(by_case[row["case_id"]],row["text"],
                intent=intents.get(row["case_id"]), population_weight=0, intent_weight=args.intent_weight)}
                for row in read_rows(args.baseline_evaluation/f"before-{partition}.jsonl")]
        else:
            before[partition] = generate(model,tokenizer,cases,count,args,"before-"+partition,intents)
        (args.output/("before-"+partition+".jsonl")).write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in before[partition]))
    anchors = defaultdict(list)
    for row in before["fit"]: anchors[row["case_id"]].append(row["action"])
    calibration = CohortCalibration(fit, anchors)
    write_report(args.output/"calibration.json",calibration.report())
    by_id = {c["case_id"]:c for c in fit}
    reward_log = args.output/"rollouts.jsonl"

    def realism_reward(prompts, completions, case_id, trainer_state=None, **kwargs):
        results = []
        with reward_log.open("a") as log:
            for key, completion in zip(case_id, completions, strict=True):
                text = completion if isinstance(completion,str) else completion[-1]["content"]
                result = score(by_id[key],text,calibration=calibration,intent=intents.get(key),
                               population_weight=args.population_weight,intent_weight=args.intent_weight)
                results.append(result["reward"])
                log.write(json.dumps(dict(case_id=key, step=trainer_state.global_step,
                                          text=text, **result),ensure_ascii=False)+"\n")
        return results

    config = GRPOConfig(output_dir=str(args.output/"trainer"), max_steps=args.steps,
        learning_rate=args.learning_rate, per_device_train_batch_size=1,
        gradient_accumulation_steps=8, num_generations=4, max_completion_length=args.max_new_tokens,
        temperature=args.temperature, top_p=1., top_k=0, beta=.02, epsilon=.2,
        loss_type="grpo", scale_rewards=False, num_iterations=1,
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant":False},
        bf16=True, fp16=False, optim="adamw_torch", lr_scheduler_type="constant",
        logging_steps=1, save_strategy="no", report_to="none", seed=args.seed, data_seed=args.seed,
        chat_template_kwargs={"enable_thinking":False}, generation_kwargs={"use_cache":True},
        mask_truncated_completions=True, disable_dropout=True, remove_unused_columns=False)
    trainer = GRPOTrainer(model=model,args=config,processing_class=tokenizer,
                          reward_funcs=realism_reward,
                          train_dataset=Dataset.from_list([dict(prompt=c["student_request"]["messages"],case_id=c["case_id"]) for c in fit]))
    model.set_adapter("default")
    initial = {k:v.detach().cpu().clone() for k,v in get_peft_model_state_dict(model,adapter_name="default").items()}
    ref_initial = {k:v.detach().cpu().clone() for k,v in get_peft_model_state_dict(model,adapter_name="ref").items()}
    result = trainer.train()
    trainer.save_state()
    model.set_adapter("default")
    final = get_peft_model_state_dict(model,adapter_name="default")
    changed = max(float((v.detach().cpu()-initial[k]).abs().max()) for k,v in final.items())
    ref_final = get_peft_model_state_dict(model,adapter_name="ref")
    require(all(torch.equal(v.detach().cpu(), ref_initial[k]) for k,v in ref_final.items()), "Reference adapter changed")
    model.save_pretrained(args.output/"adapter", selected_adapters=["default"])
    model.gradient_checkpointing_disable()
    report = dict(training=result.metrics, max_adapter_parameter_delta=changed, frozen_sft_reference_verified=True,
                  before={p:cohort_report(fit if p=="fit" else dev,r) for p,r in before.items()})
    for partition,cases,count in [("fit",fit,4),("dev",dev,2)]:
        rows = generate(model,tokenizer,cases,count,args,"after-"+partition,intents)
        (args.output/("after-"+partition+".jsonl")).write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rows))
        report.setdefault("after",{})[partition] = cohort_report(cases,rows)
    report["training_logs"] = trainer.state.log_history
    report["eos_rates"] = {f"{phase}-{partition}": float(np.mean([r["eos"] for r in read_rows(args.output/f"{phase}-{partition}.jsonl")]))
                           for phase in ("before","after") for partition in ("fit","dev")}
    write_report(args.output/"report.json",report)
    write_report(args.output/"status.json",dict(status="complete",steps=trainer.state.global_step))
    print(json.dumps(report,ensure_ascii=False),flush=True)


def main():
    p=argparse.ArgumentParser(__doc__)
    for name in ("fit","dev","model","init-adapter","output"): p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--role",choices=("customer","seller"),required=True)
    p.add_argument("--steps",type=int,default=4)
    p.add_argument("--max-new-tokens",type=int,default=1024)
    p.add_argument("--learning-rate",type=float,default=1e-6)
    p.add_argument("--baseline-evaluation",type=Path)
    p.add_argument("--temperature",type=float,default=.9)
    p.add_argument("--population-weight",type=float,default=.1)
    p.add_argument("--intent-weight",type=float,default=.1)
    p.add_argument("--seed",type=int,default=42)
    args=p.parse_args()
    try: train(args)
    except Exception as error:
        if args.output.exists():
            write_report(args.output/"status.json",dict(status="failed",error=f"{type(error).__name__}: {error}",traceback=traceback.format_exc()))
        raise

if __name__=="__main__": main()
