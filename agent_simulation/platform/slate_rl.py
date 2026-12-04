"""Market adapter for upstream discrete-action RL; no learner or Bellman update here."""

import asyncio
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from agent_simulation.agents.customer import CustomerAgent
from agent_simulation.agents.seller import SellerAgent
from agent_simulation.simulation.episode import Episode
from agent_simulation.data.common import require, canonical_digest
from agent_simulation.environment.market import MarketEnvironment
from agent_simulation.platform.pipeline import RecommendationPipeline
from agent_simulation.platform.slate import SlateBandit
from agent_simulation.platform.search import request_context
from agent_simulation.platform.slate_features import (
    SlateFeatures,
)
from agent_simulation.platform.slate_rewards import settled_reward, decision_for_slate
from agent_simulation.platform.exposure import initial_exposure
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

    def __init__(self, original, *, weights, profile):
        portfolio_id = "full-slate-portfolio-v2:" + canonical_digest(
            dict(weights=weights, profile=profile)
        )
        super().__init__(
            original.recall,
            original.ranking,
            identity=original.identity + ":" + portfolio_id,
            reranker_id=portfolio_id,
            relevance_scorer=original.relevance_scorer,
        )
        self.weights, self.profile = dict(weights), profile
        self.cycle_id = "market"
        self.prepared = None
        self.chosen = None

    @staticmethod
    def key(context):
        return (context["user_id"], context["query"], context["request_id"])

    def prepare(self, context, candidate_size, top_k):
        require(self.prepared is None, "Previous prepared slate has not been consumed")
        _, trace = super().search(context, candidate_size, top_k)
        ranked = trace["ranking"]
        history = context["recently_clicked_item_ids"][-self.ranking.history_limit :]
        candidate_context = dict(
            query=context["query"],
            products={
                str(r["item_id"]): context["products"][str(r["item_id"])]
                for r in ranked
            },
            active_prices={
                str(r["item_id"]): context["active_prices"][str(r["item_id"])]
                for r in ranked
            },
            history_categories=self.ranking.history_categories(history),
        )
        features = SlateFeatures(
            candidate_context,
            ranked,
            self.ranking.item_vectors([r["item_id"] for r in ranked]),
            self.ranking.query_embedding(context["query"]),
        )
        self.prepared = (self.key(context), trace, candidate_size, top_k, features)
        return trace

    def search(self, context, candidate_size, top_k, *, policy_state=None):
        require(
            self.prepared is not None and self.chosen is not None,
            "Prepare candidates and select a full slate before display",
        )
        key, trace, expected_size, expected_k, features = self.prepared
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
        self.validate_state(policy_state)
        result["online_decision"] = decision_for_slate(
            features,
            ids,
            policy_state,
            policy_id=self.reranker_id,
            profile=self.profile,
            weights=self.weights,
        )
        policy_state["displayed_requests"] += 1
        self.prepared = self.chosen = None
        return ids, result

    def initial_state(self):
        return dict(
            **initial_exposure(self.cycle_id),
            identity=self.reranker_id,
            displayed_requests=0,
            settled_requests=0,
        )

    def validate_state(self, state):
        require(
            state is not None and state["identity"] == self.reranker_id,
            "Missing or changed full-slate market state",
        )

    def observe(self, state, trace, action):
        self.validate_state(state)
        receipt = settled_reward(trace["online_decision"], action)
        state["settled_requests"] += 1
        return dict(slate_reward=receipt)


class SlateMarketCycle:
    """One market clock and ledger across users, with optional Seller responses."""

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
        active_sellers=(),
        seller_price_batch_size=16,
    ):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.data, self.catalog, self.market_ids = data, catalog, market_ids
        self.pipeline = PreparedSlatePipeline(
            pipeline, weights=weights, profile=profile
        )
        self.model, self.weights = model, dict(weights)
        self.profile = profile
        self.horizon, self.top_k = horizon, top_k
        self.candidate_size, self.action_count = candidate_size, action_count
        self.active_sellers = list(active_sellers)
        self.seller_price_batch_size = seller_price_batch_size
        self.runtime = None

    def reset(self, scenes, name):
        self.close()
        self.directory = self.root / name
        self.directory.mkdir()
        self.pipeline.cycle_id = name
        self.scenes = dict(scenes)
        require(
            len(self.scenes) == len(scenes) and self.scenes,
            "Distinct market customers required",
        )
        self.actors = list(self.scenes)
        self.runtime = MarketEnvironment.create(
            self.directory / "runtime.sqlite",
            self.data,
            self.market_ids,
            {actor: [] for actor in self.actors},
            top_k=self.top_k,
            catalog=self.catalog,
            active_sellers=self.active_sellers,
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
        self.seller = SellerAgent(
            self.runtime,
            self.model,
            self.model.tokenizer,
            response_style="direct",
            price_batch_size=self.seller_price_batch_size,
            price_concurrency=1,
        )
        self.episode = Episode(
            self.runtime,
            self.seller,
            self.agent,
            tick_size=1,
            max_ticks=self.horizon,
            max_concurrent_requests=1,
        )
        self.round, self.rows, self.done = 0, [], False
        self.trace = None
        self.position = len(self.actors)
        return self._next_request()

    def _next_request(self):
        """Advance market events until the platform has another slate to choose."""
        while True:
            if self.position >= len(self.actors):
                if self.trace is not None:
                    self.episode.finish_tick(
                        self.trace, self.seller_cutoff, self.customer_cutoff
                    )
                state = self.runtime.snapshot()
                if state["clock"]["status"] == "complete":
                    self.done = True
                    return None
                state, self.trace = self.runtime.claim_tick()
                self.seller_cutoff = state["simulation_step"]
                self.trace["sellers"] = self.episode.settle_sellers(
                    state["active_sellers"]
                )
                self.customer_cutoff = self.runtime.snapshot()["simulation_step"]
                self.position = 0
            self.actor = self.actors[self.position]
            self.position += 1
            state = self.runtime.snapshot()
            if state["customers"][str(self.actor)].get("exit"):
                continue
            self.run = self.agent.prepare_decision(self.actor)
            self.run["market_input_step"] = state["simulation_step"]
            if state["clock"]["tick"] == 0:
                self.run["search_query"] = dict(query=self.scenes[self.actor])
            else:
                asyncio.run(self.agent.choose_query(self.run))
            self.trace["customers"].append(self.run)
            if "search_query" in self.run:
                return self._prepare()
            # No-action and exit are ordinary market events, not fake exposures.
            self.agent.settle_staged([self.run])

    def _prepare(self):
        state = self.runtime.snapshot()
        ledger = state["platform_state"]
        self.exposure, self.targets = ledger["exposure"], ledger["target_exposure"]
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
        self.features = self.pipeline.prepared[4]
        self.ranked = ranked
        self.candidate_snapshot = dict(
            customer_id=self.actor,
            query=query,
            candidate_item_ids=ids,
            ranking_scores=[r["ranking_score"] for r in ranked],
            relevance_scores=self.features.relevance.tolist(),
            relevance_model=self.features.relevance_model,
            prices_raw=self.features.prices,
            recently_clicked_item_ids=history,
            exposure=dict(ledger["exposure"]),
            target_exposure=dict(ledger["target_exposure"]),
        )
        seed = int.from_bytes(
            hashlib.sha256(
                json.dumps([self.actor, query, self.round]).encode()
            ).digest()[:8],
            "big",
        )
        self.bank, self.sources, self.unique_actions = slate_bank(
            ranked, vectors, query_vector, self.top_k, self.action_count, seed
        )
        self.candidate_snapshot["slate_bank"] = deepcopy(self.bank)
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
                                (
                                    self.exposure.get(seller, 0.0)
                                    - self.targets.get(seller, 0.0)
                                )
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
            (self.horizon - state["clock"]["tick"]) / self.horizon,
            self.position / len(self.actors),
            sum(len(r["record"]["clicked_item_ids"]) for r in self.rows)
            / (self.horizon * len(self.actors) * self.top_k),
            sum(len(r["record"]["purchased_item_ids"]) for r in self.rows)
            / (self.horizon * len(self.actors) * self.top_k),
        ]
        return np.concatenate(
            [
                query_vector.reshape(-1) / np.linalg.norm(query_vector),
                history_vector,
                global_features,
                np.asarray(feature_rows).reshape(-1),
            ]
        ).astype(np.float32)

    def step(self, action):
        try:
            return self._step(action)
        except Exception as error:
            self.agent.logs.save(self.run, "failed", f"{type(error).__name__}: {error}")
            with self.runtime.store.transaction():
                state = self.runtime.snapshot()
                state["clock"]["status"] = "failed"
                state["clock"]["error"] = f"{type(error).__name__}: {error}"
                self.runtime.store.write(state)
            raise

    def _step(self, action):
        require(
            not self.done and 0 <= int(action) < self.action_count,
            "Invalid session action",
        )
        ids = self.bank[int(action)]
        self.pipeline.chosen = ids
        frozen_bandit_features = SlateBandit.portfolio_features(
            self.features, ids
        ).tolist()
        self.agent.open_display(self.run)
        asyncio.run(self.agent.choose_response(self.run))
        self.agent.settle_staged([self.run])
        record = deepcopy(self.run["settled_result"]["platform_update"]["slate_reward"])
        row = dict(
            round=self.round + 1,
            tick=self.runtime.snapshot()["clock"]["tick"],
            action=int(action),
            slate_bank=deepcopy(self.bank),
            proposal_sources=list(self.sources),
            candidate_snapshot=deepcopy(self.candidate_snapshot),
            candidate_snapshot_id=canonical_digest(self.candidate_snapshot),
            bandit_features=frozen_bandit_features,
            unique_actions=self.unique_actions,
            record=record,
            run_id=self.run["id"],
        )
        self.rows.append(row)
        (self.directory / "trajectory.json").write_text(
            json.dumps(self.rows, ensure_ascii=False, indent=2)
        )
        self.round += 1
        next_state = self._next_request()
        end_reason = (
            self.runtime.snapshot()["clock"].get("termination_reason")
            if self.done
            else None
        )
        row["end_reason"] = end_reason
        (self.directory / "trajectory.json").write_text(
            json.dumps(self.rows, ensure_ascii=False, indent=2)
        )
        if self.done:
            return None, record["weighted_reward"], True, row
        return next_state, record["weighted_reward"], False, row

    def close(self):
        if self.runtime is not None:
            self.runtime.close()
            self.runtime = None
        self.pipeline.prepared = self.pipeline.chosen = None
