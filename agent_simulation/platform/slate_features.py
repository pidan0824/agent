"""Public pre-decision features and sparse cosine similarity for MMR."""

import math
import numpy as np
from agent_simulation.data.common import require
from agent_simulation.platform.search import tokens

FEATURES = (
    "bias",
    "ranking_score",
    "relative_price",
    "price_known",
    "position_attention",
    "prefix_similarity",
    "prefix_seller_fraction",
    "history_category_affinity",
    "query_match",
)


def attention(position):
    """Zero-based position exposure weight; a configurable-policy modeling convention."""
    return 1 / math.log2(position + 2)


def category(product):
    return product.get("category_level3_id")


def product_terms(product):
    terms = {("title", word) for word in tokens(product["item_title"])}
    if category(product) is not None:
        terms.add(("category", str(category(product))))
    brand = product.get("brand_name")
    if brand and brand not in ("无品牌", "其他", "未知"):
        terms.add(("brand", brand))
    return terms


def similarity_matrix(products):
    """Cosine on binary public title/category/brand features; no learned semantic claim."""
    terms = [product_terms(p) for p in products]
    return np.array(
        [
            [len(a & b) / math.sqrt(len(a) * len(b)) if a and b else 0.0 for b in terms]
            for a in terms
        ],
        dtype=float,
    )


class SlateFeatures:
    def __init__(self, context, ranked):
        self.rows = ranked
        self.ids = [r["item_id"] for r in ranked]
        self.products = [context["products"][str(i)] for i in self.ids]
        self.sellers = [str(p["seller_id"]) for p in self.products]
        self.similarity = similarity_matrix(self.products)
        prices = [context["active_prices"][str(i)]["price_raw"] for i in self.ids]
        require(
            all(
                p is None or type(p) in (int, float) and math.isfinite(p) and p > 0 for p in prices
            ),
            "Invalid current candidate price",
        )
        known = [p for p in prices if p is not None]
        median = float(np.median(known)) if known else None
        self.relative_prices = [p / (p + median) if p is not None else 0.0 for p in prices]
        self.price_known = [float(p is not None) for p in prices]
        query = set(tokens(context["query"]))
        self.query_match = [
            len(query & set(tokens(p["item_title"]))) / len(query) if query else 0.0
            for p in self.products
        ]
        history = context["recently_clicked_item_ids"]
        categories = [category(context["products"].get(str(i), {})) for i in history]
        self.affinity = [
            (
                sum(c == category(p) and c is not None for c in categories) / len(history)
                if history
                else 0.0
            )
            for p in self.products
        ]
        require(
            all(math.isfinite(r["ranking_score"]) and 0 <= r["ranking_score"] <= 1 for r in ranked),
            "Online reranking requires ranking scores in [0,1]",
        )

    def at_position(self, remaining, selected):
        redundancy = (
            self.similarity[:, selected].max(axis=1) if selected else np.zeros(len(self.ids))
        )
        x = []
        for i in remaining:
            same_seller = (
                sum(self.sellers[j] == self.sellers[i] for j in selected) / len(selected)
                if selected
                else 0.0
            )
            x.append(
                [
                    1.0,
                    self.rows[i]["ranking_score"],
                    self.relative_prices[i],
                    self.price_known[i],
                    attention(len(selected)),
                    float(redundancy[i]),
                    same_seller,
                    self.affinity[i],
                    self.query_match[i],
                ]
            )
        return np.asarray(x), redundancy
