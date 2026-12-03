"""Shared Chinese BGE query similarity; failed outputs retain zero-score mass."""

import math
import os
from agent_simulation import PROJECT_ROOT
from agent_simulation.agents.schemas import has_visible_text
from agent_simulation.agents.retrieval.bge_encoder import bge_encoder


def query_action_kind(action):
    """Search text and runtime control actions occupy distinct metric spaces."""
    if not isinstance(action, dict):
        return None
    if set(action) == {"query"}:
        return "search" if isinstance(action["query"], str) and has_visible_text(action["query"]) else None
    if set(action) == {"action"} and action["action"] in ("no_action", "exit"):
        return action["action"]
    return None


def query_metrics(rows, valid):
    all_rows = rows
    valid_ids = {r["sample_id"] for r in valid if query_action_kind(r.get("prediction"))}
    matches = {r["sample_id"]: int(r["sample_id"] in valid_ids and
        query_action_kind(r["prediction"]) == query_action_kind(r.get("target"))) for r in rows}
    controls = [r for r in rows if "action" in (r.get("target") or {})]
    # Failed search records may omit their target; retain their zero-score mass.
    rows = [r for r in rows if "action" not in (r.get("target") or {})]
    valid = [r for r in valid if "query" in (r.get("target") or {}) and query_action_kind(r.get("prediction")) == "search"]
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
        "search_requests": len(rows),
        "control_requests": len(controls),
        "query_action_kind_accuracy": sum(matches.values()) / len(all_rows) if all_rows else None,
        "query_control_accuracy": sum(matches[r["sample_id"]] for r in controls) / len(controls) if controls else None,
        "action_match_by_sample": matches,
        "semantic_similarity_mean_valid_only": total / len(valid) if valid else None,
        "end_to_end_semantic_similarity_mean": total / len(rows) if rows else None,
        "semantic_similarity_encoder": encoder_id,
        "semantic_similarity_by_sample": {row["sample_id"]: scores.get(row["sample_id"], 0.0) for row in rows},
        "exact_text_rate_valid_only": hits / len(valid) if valid else None,
        "end_to_end_exact_text_rate": hits / len(rows) if rows else None,
    }

