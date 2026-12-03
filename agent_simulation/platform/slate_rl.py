"""Market adapter for upstream discrete-action RL; no learner or Bellman update here."""

import asyncio
from collections import Counter
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from agent_simulation.agents.customer import CustomerAgent
from agent_simulation.data.common import require
from agent_simulation.environment.market import MarketEnvironment
from agent_simulation.platform.pipeline import RecommendationPipeline
from agent_simulation.platform.search import request_context
from agent_simulation.platform.slate_features import (
    SlateFeatures,
    SEMANTIC_METRIC,
    attention,
)
from agent_simulation.platform.slate_rewards import settled_reward
from agent_simulation.vendor.langchain_mmr.utils import maximal_marginal_relevance


def slate_bank(ranked, vectors, query_vector, top_k, count, seed):
    """Original ranking, pinned LangChain MMR, then reproducible exploration lists."""
    ids = [r["item_id"] for r in ranked]
    k = min(top_k, len(ids))
    require(k > 0, "Cannot form a slate from empty recall")
    bank, sources = [], []

    def add(order, source):
        order = tuple(order)
        if order not in bank:
            bank.append(order)
            sources.append(source)

    add(ids[:k], "ranking")
    for coefficient in (0.25, 0.5, 0.75, 1.0):
        indices = maximal_marginal_relevance(
            query_vector.reshape(-1), vectors, lambda_mult=coefficient, k=k
        )
        add([ids[i] for i in indices], "langchain_mmr:" + str(coefficient))
    rng = np.random.default_rng(seed)
    available = math.perm(len(ids), k)
    while len(bank) < min(count, available):
        add(rng.choice(ids, size=k, replace=False).tolist(), "random_exploration")
    bank, sources = bank[:count], sources[:count]
    unique = len(bank)
    # Small recall can have fewer distinct legal lists than fixed action slots.
    while len(bank) < count:
        index = len(bank) % unique
        bank.append(bank[index])
        sources.append(sources[index])
    return [list(s) for s in bank], sources, unique


class PreparedSlatePipeline(RecommendationPipeline):
    """Freeze one recall/ranking result, then commit exactly one selected full slate."""

    def __init__(self, original):
        super().__init__(
            original.recall,
            original.ranking,
            identity=original.identity + ":full-slate-portfolio-v1",
            reranker_id="full-slate-portfolio-v1",
        )
        self.prepared = None
        self.chosen = None

    @staticmethod
    def key(context):
        return (context["user_id"], context["query"], context["request_id"])

    def prepare(self, context, candidate_size, top_k):
        require(self.prepared is None, "Previous prepared slate has not been consumed")
        _, trace = super().search(context, candidate_size, top_k)
        self.prepared = (self.key(context), trace, candidate_size, top_k)
        return trace

    def search(self, context, candidate_size, top_k, *, policy_state=None):
        require(
            self.prepared is not None and self.chosen is not None,
            "Prepare candidates and select a full slate before display",
        )
        key, trace, expected_size, expected_k = self.prepared
        require(
            (key, expected_size, expected_k)
            == (self.key(context), candidate_size, top_k),
            "Prepared market request changed",
        )
        ids = list(self.chosen)
        candidates = {r["item_id"] for r in trace["ranking"]}
        require(
            len(ids) == min(top_k, len(candidates))
            and len(set(ids)) == len(ids)
            and set(ids) <= candidates,
            "Invalid full slate",
        )
        result = deepcopy(trace)
        result["reranked_item_ids"] = ids
        self.prepared = self.chosen = None
        return ids, result


class SlateSession:
    """Finite session with real Customer Query/Response calls and fixed seller prices."""

    def __init__(
        self,
        *,
        root,
        data,
        catalog,
        market_ids,
        pipeline,
        model,
        weights,
        profile="conversion",
        horizon=4,
        top_k=5,
        candidate_size=20,
        action_count=6,
    ):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.data, self.catalog, self.market_ids = data, catalog, market_ids
        self.pipeline = PreparedSlatePipeline(pipeline)
        self.model, self.weights = model, dict(weights)
        self.profile = profile
        self.horizon, self.top_k = horizon, top_k
        self.candidate_size, self.action_count = candidate_size, action_count
        self.runtime = None

    def reset(self, actor, initial_query, name):
        self.close()
        self.directory = self.root / name
        self.directory.mkdir()
        self.runtime = MarketEnvironment.create(
            self.directory / "runtime.sqlite",
            self.data,
            self.market_ids,
            {actor: []},
            top_k=self.top_k,
            catalog=self.catalog,
            active_sellers=[],
            search_pipeline=self.pipeline,
            search_config=dict(
                backend="kuaisearch",
                candidate_size=self.candidate_size,
                pipeline_id=self.pipeline.identity,
                reranker_id=self.pipeline.reranker_id,
            ),
        )
        from agent_simulation.logs import ModelLog

        self.model.log = ModelLog(self.directory / "model_calls.jsonl")
        self.runtime.inputs.history_embedder = None
        self.agent = CustomerAgent(
            self.runtime,
            self.model,
            self.model.tokenizer,
            response_style="direct",
            response_concurrency=1,
        )
        self.actor, self.round = actor, 0
        self.exposure, self.targets = Counter(), Counter()
        self.rows, self.done = [], False
        self.run = self.agent.prepare_decision(actor)
        # Controlled initial search only; later queries/exits come from CustomerAgent.
        self.run["search_query"] = dict(query=initial_query)
        return self._prepare()

    def _prepare(self):
        state = self.runtime.snapshot()
        query = self.run["search_query"]["query"]
        full = request_context(state, self.actor, query)
        trace = self.pipeline.prepare(full, self.candidate_size, self.top_k)
        ranked = trace["ranking"]
        ids = [r["item_id"] for r in ranked]
        history = full["recently_clicked_item_ids"][
            -self.pipeline.ranking.history_limit :
        ]
        self.context = dict(
            query=query,
            products={str(i): full["products"][str(i)] for i in ids},
            active_prices={str(i): full["active_prices"][str(i)] for i in ids},
            history_categories=self.pipeline.ranking.history_categories(history),
        )
        vectors = self.pipeline.ranking.item_vectors(ids)
        query_vector = self.pipeline.ranking.query_embedding(query)
        self.features = SlateFeatures(self.context, ranked, vectors, query_vector)
        self.ranked = ranked
        seed = int.from_bytes(
            hashlib.sha256(
                json.dumps([self.actor, query, self.round]).encode()
            ).digest()[:8],
            "big",
        )
        self.bank, self.sources, self.unique_actions = slate_bank(
            ranked, vectors, query_vector, self.top_k, self.action_count, seed
        )
        index = {item: i for i, item in enumerate(ids)}
        feature_rows = []
        normal_vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
        # Candidate prices, history affinity and seller opportunity are public platform facts.
        for slate in self.bank:
            rows = []
            for item in slate:
                i = index[item]
                seller = self.features.sellers[i]
                rows.append(
                    np.concatenate(
                        [
                            normal_vectors[i],
                            [
                                ranked[i]["ranking_score"],
                                self.features.relative_prices[i],
                                self.features.relevance[i],
                                self.features.affinity[i],
                                (self.exposure[seller] - self.targets[seller])
                                / self.horizon,
                            ],
                        ]
                    )
                )
            rows.extend([np.zeros(vectors.shape[1] + 5)] * (self.top_k - len(rows)))
            feature_rows.extend(rows)
        history_vector = np.zeros(vectors.shape[1])
        if history:
            hv = self.pipeline.ranking.item_vectors(history)
            history_vector = (hv / np.linalg.norm(hv, axis=1, keepdims=True)).mean(
                axis=0
            )
        global_features = [
            (self.horizon - self.round) / self.horizon,
            sum(len(r["record"]["clicked_item_ids"]) for r in self.rows)
            / (self.horizon * self.top_k),
            sum(len(r["record"]["purchased_item_ids"]) for r in self.rows)
            / (self.horizon * self.top_k),
        ]
        return np.concatenate(
            [
                query_vector.reshape(-1) / np.linalg.norm(query_vector),
                history_vector,
                global_features,
                np.asarray(feature_rows).reshape(-1),
            ]
        ).astype(np.float32)

    def _decision(self, ids):
        f = self.features
        positions = [f.ids.index(i) for i in ids]
        eligible = sorted(set(f.sellers))
        budget = sum(attention(j) for j in range(len(ids)))
        for seller in eligible:
            self.targets[seller] += budget / len(eligible)
        before = sum(abs(self.exposure[s] - self.targets[s]) for s in eligible)
        rows = []
        for j, i in enumerate(positions):
            self.exposure[f.sellers[i]] += attention(j)
            rows.append(
                dict(
                    item_id=f.ids[i],
                    seller_id=int(f.sellers[i]),
                    price_raw=f.prices[i],
                    category_id=f.products[i].get("category_level3_id"),
                    semantic_relevance=float(f.relevance[i]),
                    exposure_weight=attention(j),
                )
            )
        after = sum(abs(self.exposure[s] - self.targets[s]) for s in eligible)
        return dict(
            policy_id=self.pipeline.reranker_id,
            profile=self.profile,
            weights=self.weights,
            selected=rows,
            eligible_sellers=list(map(int, eligible)),
            candidate_item_ids=f.ids,
            candidate_category_ids=[p.get("category_level3_id") for p in f.products],
            diversity=f.diversity(positions),
            fairness_applicable=len(eligible) > 1,
            fairness_gap_before=before,
            fairness_gap_after=after,
            exposure_budget=budget,
            value_scale_raw=sum(
                sorted([p for p in f.prices if p is not None], reverse=True)[: len(ids)]
            ),
            semantic_metric=SEMANTIC_METRIC,
        )

    def step(self, action):
        try:
            return self._step(action)
        except Exception as error:
            self.agent.logs.save(self.run, "failed", f"{type(error).__name__}: {error}")
            raise

    def _step(self, action):
        require(
            not self.done and 0 <= int(action) < self.action_count,
            "Invalid session action",
        )
        ids = self.bank[int(action)]
        self.pipeline.chosen = ids
        self.agent.open_display(self.run)
        decision = self._decision(ids)
        asyncio.run(self.agent.choose_response(self.run))
        chosen = deepcopy(self.run["result"]["response"])
        self.agent.settle_staged([self.run])
        record = settled_reward(decision, chosen)
        record.update(
            customer_id=self.actor,
            query=self.context["query"],
            request_id=self.run["displayed_list"]["request_id"],
        )
        row = dict(
            round=self.round + 1,
            action=int(action),
            slate_bank=deepcopy(self.bank),
            proposal_sources=list(self.sources),
            unique_actions=self.unique_actions,
            record=record,
            run_id=self.run["id"],
        )
        self.rows.append(row)
        self.round += 1
        end_reason = None
        if self.round >= self.horizon:
            self.done, end_reason = True, "finite_horizon"
        else:
            self.run = self.agent.prepare_decision(self.actor)
            asyncio.run(self.agent.choose_query(self.run))
            if "result" in self.run:
                require(
                    self.run["result"] == {"action": "exit"},
                    "Unexpected untimed query control action",
                )
                self.agent.settle_staged([self.run])
                self.done, end_reason = True, "customer_exit"
        row["end_reason"] = end_reason
        (self.directory / "trajectory.json").write_text(
            json.dumps(self.rows, ensure_ascii=False, indent=2)
        )
        if self.done:
            return None, record["weighted_reward"], True, row
        return self._prepare(), record["weighted_reward"], False, row

    def close(self):
        if self.runtime is not None:
            self.runtime.close()
            self.runtime = None
        self.pipeline.prepared = self.pipeline.chosen = None
