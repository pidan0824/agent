"""Compose recall, ranking and reranking for the configured platform."""

from copy import deepcopy
import math
import json
from pathlib import Path
import numpy as np
from agent_simulation.data.common import require


ASSET_PATH_FIELDS = (
    "recall_encoder",
    "recall_vectors",
    "recall_item_ids",
    "ranking_checkpoint",
    "ranking_text_encoder",
    "ranking_items",
    "ranking_users",
    "ranking_item_vectors",
    "ranking_embedding_index",
    "item_id_map",
    "user_id_map",
)


def normalize_ranking_users(users):
    """Adapt catalogue fields without modifying the pinned official collator."""
    return {
        user_id: dict(row, age=row.get("age_bucket", row.get("age")))
        for user_id, row in users.items()
    }


class RecommendationPipeline:
    def __init__(
        self,
        recall,
        ranking,
        *,
        identity,
        rerank=None,
        reranker_id="identity",
        online_policy=None,
        candidate_vectors=None,
        query_vector=None,
        relevance_scorer=None,
    ):
        require(
            bool(identity) and bool(reranker_id),
            "Platform component identities are required",
        )
        require(
            rerank is None or reranker_id != "identity",
            "Custom reranker requires an explicit ID",
        )
        require(online_policy is None or rerank is None, "Choose one reranking policy")
        require(
            online_policy is None
            or (callable(candidate_vectors) and callable(query_vector)),
            "Online slate policy requires semantic candidate vectors",
        )
        self.relevance_scorer = relevance_scorer
        self.query_vector = query_vector
        self.candidate_vectors = candidate_vectors
        self.online_policy = online_policy
        if online_policy is not None:
            reranker_id = online_policy.identity
        self.recall, self.ranking, self.rerank = recall, ranking, rerank
        self.identity, self.reranker_id = identity, reranker_id

    def validate_coverage(self, state):
        market_ids = set(map(int, state["products"]))
        user_ids = set(map(int, state["customers"]))
        history_ids = {
            p["item_id"]
            for customer in state["customers"].values()
            for event in customer["observed_history"] + customer["simulation_history"]
            for p in event["clicked_items"]
        }
        for component in (self.recall, self.ranking):
            validate = getattr(component, "validate_coverage", None)
            if validate is not None:
                validate(market_ids, user_ids, history_ids)

    def initial_state(self):
        return (
            self.online_policy.initial_state()
            if self.online_policy is not None
            else None
        )

    def validate_state(self, state):
        if self.online_policy is not None:
            require(state is not None, "Online reranking state is missing")
            self.online_policy.validate_state(state)

    def set_profile(self, state, name):
        require(self.online_policy is not None, "No online reranker configured")
        return self.online_policy.set_profile(state, name)

    def observe(self, state, trace, action):
        if self.online_policy is None:
            return None
        updated, receipt = self.online_policy.observe(
            state, trace["online_decision"], action
        )
        state.clear()
        state.update(updated)
        return receipt

    def search(self, context, candidate_size, top_k, *, policy_state=None):
        """Update only caller-owned transactional state; the pipeline owns no learned state."""
        require(
            type(top_k) is int
            and type(candidate_size) is int
            and 0 < top_k <= candidate_size,
            "Invalid platform candidate or Top-K size",
        )
        # Catalogue lookup maps never cross a model stage boundary.
        shared = {
            k: deepcopy(v)
            for k, v in context.items()
            if k
            not in (
                "products",
                "active_prices",
                "market_item_ids",
                "recently_clicked_item_ids",
            )
        }
        shared["recently_clicked_item_ids"] = list(
            context.get("recently_clicked_item_ids", [])[
                -getattr(self.ranking, "history_limit", 20) :
            ]
        )
        recalled = self.recall(
            {**deepcopy(shared), "market_item_ids": list(context["market_item_ids"])},
            candidate_size,
        )
        ids = [r["item_id"] for r in recalled]
        candidates = set(ids)
        require(
            len(ids) <= candidate_size
            and len(ids) == len(candidates)
            and candidates <= set(context["market_item_ids"]),
            "Recall must return distinct visible market products",
        )
        ranking_ids = list(ids)
        scores = self.ranking(deepcopy(shared), ranking_ids) if ids else []
        require(ranking_ids == ids, "Ranking must preserve candidate ID order")
        scores = list(map(float, scores))
        require(
            len(scores) == len(ids) and all(map(math.isfinite, scores)),
            "Ranking must score every recalled candidate",
        )
        ranked = [
            dict(row, ranking_score=score) for row, score in zip(recalled, scores)
        ]
        ranked.sort(key=lambda row: (-row["ranking_score"], row["item_id"]))
        if self.relevance_scorer is not None and ranked:
            values = self.relevance_scorer(
                shared["query"],
                [context["products"][str(r["item_id"])] for r in ranked],
            )
            require(
                len(values) == len(ranked)
                and all(math.isfinite(v) and 0 <= v <= 1 for v in values),
                "Invalid supervised relevance scores",
            )
            for row, value in zip(ranked, values, strict=True):
                row["relevance_score"] = float(value)
                row["relevance_model"] = self.relevance_scorer.identity
        policy_trace, updated = None, None
        if self.online_policy is not None or self.rerank is not None:
            history = shared["recently_clicked_item_ids"]
            history_categories = getattr(self.ranking, "history_categories", None)
            categories = (
                history_categories(history)
                if history_categories
                else [
                    context["products"][str(i)].get("category_level3_id")
                    for i in history
                    if str(i) in context["products"]
                ]
            )
            stage = {
                **shared,
                "recently_clicked_item_ids": history,
                "history_categories": categories,
                "market_item_ids": list(ids),
                "products": {
                    str(i): deepcopy(context["products"][str(i)]) for i in ids
                },
                "active_prices": {
                    str(i): deepcopy(context["active_prices"][str(i)]) for i in ids
                },
            }
        if self.online_policy is not None:
            self.validate_state(policy_state)
            selected, policy_trace, updated = self.online_policy.select(
                stage,
                ranked,
                top_k,
                policy_state,
                embeddings=self.candidate_vectors([r["item_id"] for r in ranked]),
                query_embedding=self.query_vector(stage["query"]),
            )
        elif self.rerank is None:
            selected = [row["item_id"] for row in ranked[:top_k]]
        else:
            selected = list(self.rerank(stage, deepcopy(ranked), top_k))
        selected_ids = set(selected)
        require(
            len(selected) == min(top_k, len(ids))
            and len(selected_ids) == len(selected)
            and selected_ids <= candidates,
            "Re-ranking must return an ordered Top-K from candidates",
        )
        if updated is not None:
            policy_state.clear()
            policy_state.update(updated)
        return selected, {
            **({"online_decision": policy_trace} if policy_trace is not None else {}),
            "pipeline_id": self.identity,
            "reranker_id": self.reranker_id,
            "recall": recalled,
            "ranking": ranked,
            "reranked_item_ids": selected,
        }


def load_pipeline(
    manifest_path,
    *,
    rerank=None,
    reranker_id="identity",
    online_policy=None,
    mmr_lambda=None,
):
    """Load the models and product features listed in the local manifest."""
    from agent_simulation.inference import resolve_device
    from agent_simulation.platform.ranking import OfficialRanking
    from agent_simulation.platform.recall import DPRRecall

    require(
        mmr_lambda is None or (online_policy is None and rerank is None),
        "Choose either standard MMR or a custom/online reranker",
    )
    path = Path(manifest_path).resolve()
    require(path.is_file(), "Missing KuaiSearch platform asset manifest: " + str(path))
    spec = json.loads(path.read_text())
    require(
        spec["schema"] == "kuaisearch-platform-assets-v1",
        "Unknown platform asset schema",
    )
    paths = {name: (path.parent / spec[name]).resolve() for name in ASSET_PATH_FIELDS}
    for name, asset in paths.items():
        require(
            asset.exists(), f"Missing trained/prepared platform asset {name}: {asset}"
        )
    import torch
    from transformers import BertModel, BertTokenizer, AutoModel, AutoTokenizer

    device = resolve_device(spec.get("device", "auto"))
    recall_encoder = (
        BertModel.from_pretrained(
            paths["recall_encoder"], add_pooling_layer=False, local_files_only=True
        )
        .to(device)
        .eval()
    )
    recall_tokenizer = BertTokenizer.from_pretrained(
        paths["recall_encoder"], local_files_only=True
    )
    recall = DPRRecall(
        recall_encoder,
        recall_tokenizer,
        np.load(paths["recall_vectors"], mmap_mode="r"),
        np.load(paths["recall_item_ids"], allow_pickle=False),
        device=device,
    )
    from agent_simulation.platform.ranking import models
    from agent_simulation.platform.ranking.datasets import TrainingDataProcessor

    processor = TrainingDataProcessor.__new__(TrainingDataProcessor)

    def read_jsonl(asset, key):
        with asset.open() as stream:
            return {
                row[key]: row
                for line in stream
                if line.strip()
                for row in [json.loads(line)]
            }

    processor.item_corpus = read_jsonl(paths["ranking_items"], "item_id")
    processor.user_features = normalize_ranking_users(
        read_jsonl(paths["ranking_users"], "user_id")
    )
    processor.max_history_len = spec["max_history_len"]
    require(
        type(processor.max_history_len) is int and processor.max_history_len > 0,
        "Invalid official Ranking history limit",
    )
    processor.item_emb = np.load(paths["ranking_item_vectors"], mmap_mode="r")
    processor.item_id2idx = {
        int(k): v
        for k, v in json.loads(paths["ranking_embedding_index"].read_text()).items()
    }
    model_name = spec["ranking_model"]
    names = {
        "DIN": "DINModel",
        "DNN": "DNNModel",
        "WideDeep": "WideDeepModel",
        "DCNv1": "DCNModel",
        "DCNv2": "DCNModel",
    }
    require(model_name in names, "Unknown official Ranking model")
    kwargs = dict(spec["ranking_model_kwargs"])
    if model_name.startswith("DCN"):
        kwargs["version"] = "v1" if model_name == "DCNv1" else "v2"
    with torch.device("meta"):
        model = getattr(models, names[model_name])(**kwargs)
    from agent_simulation.platform.ranking.checkpoints import load_checkpoint

    load_checkpoint(model, paths["ranking_checkpoint"], assign=True)
    model.to(device).eval().requires_grad_(False)
    text_model = (
        AutoModel.from_pretrained(paths["ranking_text_encoder"], local_files_only=True)
        .to(device)
        .eval()
    )
    tokenizer = AutoTokenizer.from_pretrained(
        paths["ranking_text_encoder"], local_files_only=True
    )

    def mapping(name):
        return {int(k): int(v) for k, v in json.loads(paths[name].read_text()).items()}

    ranking = OfficialRanking(
        model,
        processor,
        text_model,
        tokenizer,
        mapping("item_id_map"),
        mapping("user_id_map"),
        device=device,
    )
    if mmr_lambda is not None:
        from agent_simulation.platform.mmr import EmbeddingMMR

        rerank = EmbeddingMMR(ranking, mmr_lambda)
        reranker_id = rerank.identity
    relevance_scorer = None
    if spec.get("relevance_model") is not None:
        from agent_simulation.platform.relevance import RelevanceScorer

        relevance_scorer = RelevanceScorer(
            path.parent / spec["relevance_model"], device=device
        )
    return RecommendationPipeline(
        recall,
        ranking,
        identity=spec["identity"],
        rerank=rerank,
        reranker_id=reranker_id,
        online_policy=online_policy,
        candidate_vectors=ranking.item_vectors,
        query_vector=ranking.query_embedding,
        relevance_scorer=relevance_scorer,
    )
