"""Candidate-scoped semantic and public-state features for slate selection."""

import math
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from agent_simulation.data.common import require

FEATURES = (
    "bias",
    "ranking_score",
    "relative_price",
    "price_known",
    "position_attention",
    "mean_prefix_similarity",
    "prefix_seller_fraction",
    "history_category_affinity",
    "query_similarity",
)
SEMANTIC_METRIC = "bge-title-cls:mean-pairwise-cosine-distance/2:v1"


def attention(position):
    return 1 / math.log2(position + 2)


class SlateFeatures:
    def __init__(self, context, ranked, embeddings, query_embedding):
        self.rows = ranked
        self.ids = [r["item_id"] for r in ranked]
        self.products = [context["products"][str(i)] for i in self.ids]
        self.sellers = [str(p["seller_id"]) for p in self.products]
        vectors = np.asarray(embeddings, dtype=float)
        query = np.asarray(query_embedding, dtype=float).reshape(1, -1)
        require(
            vectors.ndim == 2
            and len(vectors) == len(self.ids)
            and query.shape[1] == vectors.shape[1]
            and np.isfinite(vectors).all()
            and np.isfinite(query).all(),
            "Invalid candidate/query semantic vectors",
        )
        require(
            not len(vectors) or (np.linalg.norm(vectors, axis=1) > 0).all(),
            "Zero semantic product vector",
        )
        require(np.linalg.norm(query) > 0, "Zero semantic query vector")
        self.similarity = (
            np.clip(cosine_similarity(vectors), -1, 1)
            if len(vectors)
            else np.empty((0, 0))
        )
        self.distance = (1 - self.similarity) / 2
        np.fill_diagonal(self.distance, 0)
        self.query_similarity = (
            (np.clip(cosine_similarity(vectors, query)[:, 0], -1, 1) + 1) / 2
            if len(vectors)
            else np.empty(0)
        )
        labelled = [row.get("relevance_model") for row in ranked]
        require(
            not any(labelled) or all(labelled) and len(set(labelled)) == 1,
            "Mixed candidate relevance models",
        )
        self.relevance_model = (
            labelled[0] if labelled and labelled[0] else "bge-cosine-proxy"
        )
        self.relevance = (
            np.asarray([r["relevance_score"] for r in ranked], dtype=float)
            if any(labelled)
            else self.query_similarity
        )
        require(
            np.isfinite(self.relevance).all()
            and ((self.relevance >= 0) & (self.relevance <= 1)).all(),
            "Invalid relevance score",
        )
        self.prices = [context["active_prices"][str(i)]["price_raw"] for i in self.ids]
        require(
            all(
                p is None or type(p) in (int, float) and math.isfinite(p) and p > 0
                for p in self.prices
            ),
            "Invalid current candidate price",
        )
        known = [p for p in self.prices if p is not None]
        median = float(np.median(known)) if known else None
        self.relative_prices = [
            p / (p + median) if p is not None else 0.0 for p in self.prices
        ]
        self.price_known = [float(p is not None) for p in self.prices]
        categories = [c for c in context["history_categories"] if c is not None]
        self.affinity = [
            (
                sum(c == p.get("category_level3_id") for c in categories)
                / len(categories)
                if categories
                else 0.0
            )
            for p in self.products
        ]
        require(
            all(
                math.isfinite(r["ranking_score"]) and 0 <= r["ranking_score"] <= 1
                for r in ranked
            ),
            "Online reranking requires ranking scores in [0,1]",
        )

    def diversity(self, selected):
        if len(selected) < 2:
            return 0.0
        matrix = self.distance[np.ix_(selected, selected)]
        return float(matrix[np.triu_indices(len(selected), 1)].mean())

    def at_position(self, remaining, selected):
        rows = []
        for i in remaining:
            similarity = float(self.similarity[i, selected].mean()) if selected else 0.0
            same_seller = (
                sum(self.sellers[j] == self.sellers[i] for j in selected)
                / len(selected)
                if selected
                else 0.0
            )
            rows.append(
                [
                    1.0,
                    self.rows[i]["ranking_score"],
                    self.relative_prices[i],
                    self.price_known[i],
                    attention(len(selected)),
                    similarity,
                    same_seller,
                    self.affinity[i],
                    self.query_similarity[i],
                ]
            )
        return np.asarray(rows)
