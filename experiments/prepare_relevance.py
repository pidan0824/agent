"""Prepare aligned data and invoke the pinned KuaiSearch Cross-Encoder trainer.

The learner, loss, optimizer and validation selection remain upstream/Transformers.
Only the input projection and train/inference token-type mismatch are adapted.
"""

import argparse
from collections import Counter
import json
from pathlib import Path

from agent_simulation.data.common import require, sha256
from agent_simulation.platform.relevance import product_text, TEXT_FORMAT


UPSTREAM_COMMIT = "88a545d6ada3a9a237e2b231b3321ddb83deb0a2"
SOURCE_HASHES = {
    "dataset.py": "c406c79ee57b9108f4113e81d4c340acf7395f3c43dae13498afd0a809b9a3eb",
    "parameters.py": "dc1d2a6b6c71ef9b4b26759e6f1ed964e8d632f5feb3f78db5e0056b7ddebf39",
    "train.py": "55ad75a3c91930ecdff4ee39ec5dc2c57b8cc4d9b796910f810d702b7e3d7028",
}


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def prepare(output, *, upstream, raw, model, epochs):
    require(not output.exists(), "Choose a new relevance experiment directory")
    source = upstream / "relevance/crossencoder"
    for name, expected in SOURCE_HASHES.items():
        require(sha256(source / name) == expected, "Upstream trainer changed: " + name)
    lookup = {}
    for line in raw.open():
        row = json.loads(line)
        key = (
            row["query"],
            "; ".join(
                str(row.get(k) or "")
                for k in ("item_title", "brand", "seller_name", "attr_value")
            ),
        )
        require(key not in lookup, "Ambiguous original relevance pair")
        lookup[key] = row
    output.mkdir(parents=True)
    code, data = output / "upstream", output / "data"
    code.mkdir()
    data.mkdir()
    report = dict(
        upstream_commit=UPSTREAM_COMMIT,
        original_source_hashes=SOURCE_HASHES,
        raw_sha256=sha256(raw),
        text_format=TEXT_FORMAT,
        positive_label="original score == 3",
        splits={},
        adaptations=[
            "Use title, brand and seller name available at platform inference.",
            "Preserve tokenizer token_type_ids in upstream training dataset.",
            "Set model.eval() explicitly before upstream test inference.",
        ],
    )
    seen = set()
    for split in ("train", "valid", "test"):
        original = upstream / ("relevance/data/rank." + split + ".jsonl")
        records = []
        for line in original.open():
            row = json.loads(line)
            key = (row["query"], row["text"])
            require(
                key in lookup and key not in seen, "Missing or overlapping source pair"
            )
            seen.add(key)
            original_row = lookup[key]
            require(
                row["label"] == int(original_row["score"] == 3), "Unknown label mapping"
            )
            text = product_text({**original_row, "brand_name": original_row["brand"]})
            records.append(dict(query=row["query"], text=text, label=row["label"]))
        target = data / (split + ".jsonl")
        target.write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records)
        )
        report["splits"][split] = dict(
            rows=len(records),
            labels=dict(Counter(r["label"] for r in records)),
            sha256=sha256(target),
            original_sha256=sha256(original),
        )
    for name in SOURCE_HASHES:
        text = (source / name).read_text()
        if name == "dataset.py":
            old = """            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),"""
            require(text.count(old) == 1, "Upstream dataset patch no longer matches")
            text = text.replace(
                old,
                "            **{key: value.flatten() for key, value in encoding.items()},",
            )
        if name == "train.py":
            text = text.replace(
                "trainer.save_state()", "trainer.save_state()\nmodel.eval()"
            )
        (code / name).write_text(text)
    report["executed_source_hashes"] = {
        name: sha256(code / name) for name in SOURCE_HASHES
    }
    config = dict(
        model_name_or_path=str(model.resolve()),
        output_dir=str((output / "checkpoint").resolve()),
        cache=str((output / "cache").resolve()),
        max_seq_length=256,
        per_device_train_batch_size=64,
        per_device_eval_batch_size=128,
        gradient_accumulation_steps=1,
        num_train_epochs=epochs,
        learning_rate=2e-5,
        warmup_ratio=0.01,
        weight_decay=1e-4,
        do_train=True,
        do_eval=True,
        do_predict=True,
        train_file=str((data / "train.jsonl").resolve()),
        validation_file=str((data / "valid.jsonl").resolve()),
        test_file=str((data / "test.jsonl").resolve()),
        save_strategy="epoch",
        eval_strategy="epoch",
        greater_is_better=False,
        metric_for_best_model="loss",
        use_fast_tokenizer=True,
        bf16=True,
        save_total_limit=2,
        report_to=[],
        dataloader_num_workers=2,
        logging_steps=50,
        seed=42,
    )
    write(output / "train.json", config)
    write(output / "preparation.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--upstream", type=Path, default=Path("../references/KuaiSearch")
    )
    parser.add_argument(
        "--raw",
        type=Path,
        default=Path("data/kuaisearch/full/source/raw/relevance/train.jsonl"),
    )
    parser.add_argument(
        "--model", type=Path, default=Path("models/platform/bert-base-chinese")
    )
    parser.add_argument("--epochs", type=int, default=5)
    args = parser.parse_args()
    prepare(
        args.output,
        upstream=args.upstream,
        raw=args.raw,
        model=args.model,
        epochs=args.epochs,
    )
