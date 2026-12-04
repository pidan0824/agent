"""Evaluate frozen Cross-Encoder and current BGE proxy on untouched relevance pairs."""

import argparse
import json
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    accuracy_score,
    f1_score,
)

from agent_simulation.data.common import require, sha256
from agent_simulation.platform.relevance import RelevanceScorer, TEXT_FORMAT


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def metrics(labels, scores, *, threshold=None):
    result = dict(
        roc_auc=roc_auc_score(labels, scores),
        average_precision=average_precision_score(labels, scores),
    )
    if threshold is not None:
        predicted = scores >= threshold
        result.update(
            accuracy=accuracy_score(labels, predicted),
            macro_f1=f1_score(labels, predicted, average="macro"),
            threshold=threshold,
        )
    return result


def evaluate(root, device):
    prep = json.loads((root / "preparation.json").read_text())
    state = json.loads((root / "checkpoint/trainer_state.json").read_text())
    require(
        state["global_step"] > 0 and state["best_model_checkpoint"],
        "Training is incomplete",
    )
    weights = root / "checkpoint/model.safetensors"
    model_hash = sha256(weights)
    manifest = dict(
        schema="supervised-relevance-v1",
        identity="kuaisearch-bert-relevance:" + model_hash,
        checkpoint="checkpoint",
        max_length=256,
        text_format=TEXT_FORMAT,
        positive_label=prep["positive_label"],
        weights_sha256=model_hash,
        upstream_commit=prep["upstream_commit"],
        preparation_sha256=sha256(root / "preparation.json"),
    )
    # This file identifies a completed checkpoint; metrics are independently saved below.
    write(root / "model.json", manifest)
    scorer = RelevanceScorer(root / "model.json", device=device, batch_size=128)
    reports = {}
    scored = {}
    for split in ("valid", "test"):
        path = root / ("data/" + split + ".jsonl")
        require(
            sha256(path) == prep["splits"][split]["sha256"], "Evaluation data changed"
        )
        rows = [json.loads(x) for x in path.read_text().splitlines()]
        scores = scorer.score_pairs(
            [r["query"] for r in rows], [r["text"] for r in rows]
        )
        reports[split] = dict(
            pairs=len(rows),
            supervised=metrics([r["label"] for r in rows], scores, threshold=0.5),
        )
        scored[split] = (rows, scores)
        write(
            root / (split + "-scores.json"),
            [
                dict(
                    source_row=i,
                    query=r["query"],
                    text=r["text"],
                    label=r["label"],
                    score=float(v),
                )
                for i, (r, v) in enumerate(zip(rows, scores, strict=True))
            ],
        )
    del scorer
    torch.cuda.empty_cache()
    model_path = Path("models/bge-small-zh-v1.5")
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = (
        AutoModel.from_pretrained(model_path, local_files_only=True).to(device).eval()
    )

    def encode(texts):
        batches = []
        with torch.inference_mode():
            for start in range(0, len(texts), 128):
                batch = tokenizer(
                    texts[start : start + 128],
                    padding=True,
                    truncation=True,
                    max_length=32,
                    return_tensors="pt",
                ).to(device)
                vectors = model(**batch).last_hidden_state[:, 0, :].float()
                batches.append(
                    torch.nn.functional.normalize(vectors, dim=-1).cpu().numpy()
                )
        return np.concatenate(batches)

    original = Path("../references/KuaiSearch/relevance/data")
    raw = [
        json.loads(x)
        for x in Path("data/kuaisearch/full/source/raw/relevance/train.jsonl")
        .read_text()
        .splitlines()
    ]
    lookup = {
        (
            r["query"],
            "; ".join(
                str(r.get(k) or "")
                for k in ("item_title", "brand", "seller_name", "attr_value")
            ),
        ): r["item_title"]
        for r in raw
    }
    for split, (rows, scores) in scored.items():
        originals = [
            json.loads(x)
            for x in (original / ("rank." + split + ".jsonl")).read_text().splitlines()
        ]
        require(
            sha256(original / ("rank." + split + ".jsonl"))
            == prep["splits"][split]["original_sha256"],
            "Original split changed",
        )
        queries = encode([r["query"] for r in rows])
        titles = encode([lookup[(r["query"], r["text"])] for r in originals])
        baseline = (np.clip((queries * titles).sum(axis=1), -1, 1) + 1) / 2
        reports[split]["bge_title_proxy"] = metrics(
            [r["label"] for r in rows], baseline
        )
    report = dict(
        model=manifest,
        training_steps=state["global_step"],
        completed_epochs=state["epoch"],
        selected_checkpoint=state["best_model_checkpoint"],
        best_validation_loss=state["best_metric"],
        results=reports,
    )
    write(root / "evaluation.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


def bind_platform_model(root, base_assets, output_assets):
    from agent_simulation.platform.pipeline import ASSET_PATH_FIELDS

    require(not output_assets.exists(), "Choose a new bound platform manifest")
    base_assets = base_assets.resolve()
    spec = json.loads(base_assets.read_text())
    model = json.loads((root / "model.json").read_text())
    require(
        (root / "evaluation.json").is_file(),
        "Evaluate the trained model before binding",
    )
    for field in ASSET_PATH_FIELDS:
        spec[field] = str((base_assets.parent / spec[field]).resolve())
    spec["relevance_model"] = str((root / "model.json").resolve())
    spec["identity"] += ":" + model["identity"]
    output_assets.parent.mkdir(parents=True, exist_ok=True)
    write(output_assets, spec)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--base-assets", type=Path)
    parser.add_argument("--output-assets", type=Path)
    parser.add_argument("--bind-only", action="store_true")
    args = parser.parse_args()
    require(
        (args.base_assets is None) == (args.output_assets is None),
        "Specify both base and output platform manifests",
    )
    require(
        not args.bind_only or args.base_assets is not None,
        "Binding requires platform manifests",
    )
    if not args.bind_only:
        evaluate(args.root, args.device)
    if args.base_assets is not None:
        bind_platform_model(args.root, args.base_assets, args.output_assets)
