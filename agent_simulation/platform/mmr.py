"""Standard embedding MMR, using the unchanged pinned LangChain implementation."""

import math
import numpy as np

from agent_simulation.data.common import require
from agent_simulation.vendor.langchain_mmr.utils import maximal_marginal_relevance


class EmbeddingMMR:
    """Semantic relevance/diversity baseline, not a conversion/fairness optimizer."""

    def __init__(self, ranking, lambda_mult):
        require(
            math.isfinite(lambda_mult) and 0 <= lambda_mult <= 1,
            "MMR lambda must be between 0 and 1",
        )
        self.ranking = ranking
        self.lambda_mult = float(lambda_mult)
        self.identity = f"langchain-core-0.3.79-mmr:bge-cls:lambda={self.lambda_mult}"

    def __call__(self, context, ranked, top_k):
        if not ranked:
            return []
        ids = [row["item_id"] for row in ranked]
        processor = self.ranking.processor
        vectors = np.asarray(
            [
                processor.item_emb[processor.item_id2idx[self.ranking.item_id_map[item]]]
                for item in ids
            ],
            dtype=np.float32,
        )
        query = self.ranking.query_embedding(context["query"])[0]
        require(
            np.isfinite(vectors).all() and np.isfinite(query).all(),
            "MMR embeddings contain nonfinite values",
        )
        indices = maximal_marginal_relevance(query, vectors, lambda_mult=self.lambda_mult, k=top_k)
        return [ids[i] for i in indices]
