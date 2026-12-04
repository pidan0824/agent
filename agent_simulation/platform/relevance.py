"""Frozen supervised query-product relevance with identical train/runtime text."""

import json
from pathlib import Path
import numpy as np

from agent_simulation.data.common import require


TEXT_FIELDS = ("item_title", "brand_name", "seller_name")
TEXT_FORMAT = "title-brand-seller:semicolon:v1"


def product_text(product):
    return "; ".join(str(product.get(key) or "").strip() for key in TEXT_FIELDS)


class RelevanceScorer:
    def __init__(self, manifest, *, device="cpu", batch_size=64):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        manifest = Path(manifest).resolve()
        self.spec = json.loads(manifest.read_text())
        require(
            self.spec["schema"] == "supervised-relevance-v1"
            and self.spec["text_format"] == TEXT_FORMAT,
            "Relevance text contract mismatch",
        )
        self.identity = self.spec["identity"]
        checkpoint = (manifest.parent / self.spec["checkpoint"]).resolve()
        self.tokenizer = AutoTokenizer.from_pretrained(
            checkpoint, local_files_only=True
        )
        self.model = (
            AutoModelForSequenceClassification.from_pretrained(
                checkpoint, local_files_only=True
            )
            .to(device)
            .eval()
            .requires_grad_(False)
        )
        require(
            self.model.config.num_labels == 2, "Expected binary relevance checkpoint"
        )
        self.device, self.batch_size = device, batch_size

    def score_texts(self, query, texts):
        return self.score_pairs([query] * len(texts), texts)

    def score_pairs(self, queries, texts):
        import torch

        require(len(queries) == len(texts), "Relevance pair count mismatch")
        scores = []
        with torch.inference_mode():
            for start in range(0, len(texts), self.batch_size):
                batch = texts[start : start + self.batch_size]
                encoded = self.tokenizer(
                    queries[start : start + len(batch)],
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=self.spec["max_length"],
                    return_tensors="pt",
                ).to(self.device)
                logits = self.model(**encoded).logits
                scores.extend(logits.float().softmax(-1)[:, 1].cpu().tolist())
        return np.asarray(scores, dtype=float)

    def __call__(self, query, products):
        return self.score_texts(query, [product_text(p) for p in products])
