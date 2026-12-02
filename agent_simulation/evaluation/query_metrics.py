"""Shared Chinese BGE query similarity; failed outputs retain zero-score mass."""

import math
import os
from agent_simulation import PROJECT_ROOT
from agent_simulation.agents.schemas import has_visible_text
from agent_simulation.agents.retrieval.bge_encoder import bge_encoder


def query_metrics(rows, valid):
    scores, different = {}, {}
    hits = 0
    for row in valid:
        sample_id = row["sample_id"]
        prediction, target = row["prediction"]["query"], row["target"]["query"]
        hits += prediction == target
        prediction, target = prediction.strip(), target.strip()
        if not has_visible_text(prediction) or not has_visible_text(target):
            scores[sample_id] = 0.0
        elif prediction == target:
            scores[sample_id] = 1.0
        else:
            different[sample_id] = (prediction, target)

    encoder_id = None
    if different:
        path = os.environ.get("MEMORY_BGE_PATH", str(PROJECT_ROOT / "models/bge-small-zh-v1.5"))
        # Keep this small postprocessing pass off the generation model's GPU.
        encoder, encoder_id = bge_encoder(path, device="cpu")
        texts = list(dict.fromkeys(text for pair in different.values() for text in pair))
        vectors = dict(zip(texts, encoder.encode_many(texts)))
        # The encoder already returns unit vectors. Zero is the floor for failed requests.
        for sample_id, (prediction, target) in different.items():
            cosine = float(vectors[prediction] @ vectors[target])
            scores[sample_id] = max(0.0, min(1.0, cosine))

    total = math.fsum(scores.values())
    return {
        "semantic_similarity_mean_valid_only": total / len(valid) if valid else None,
        "end_to_end_semantic_similarity_mean": total / len(rows) if rows else None,
        "semantic_similarity_encoder": encoder_id,
        "semantic_similarity_by_sample": {row["sample_id"]: scores.get(row["sample_id"], 0.0) for row in rows},
        "exact_text_rate_valid_only": hits / len(valid) if valid else None,
        "end_to_end_exact_text_rate": hits / len(rows) if rows else None,
    }

