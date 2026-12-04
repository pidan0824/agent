"""Paired DQN/Bandit on shared market-cycle data, candidates and reward receipts."""

import argparse
from contextlib import closing
import hashlib
import json
from pathlib import Path

import numpy as np

from agent_simulation.data.catalog import Catalog, DataRepository
from agent_simulation.data.common import require
from agent_simulation.platform.pipeline import load_pipeline
from agent_simulation.data.market_scope import load_market_scope
from agent_simulation.platform.slate_rl import SlateMarketCycle
from agent_simulation.platform.slate import SlateBandit
from agent_simulation.platform.slate_metrics import summarize_slates
from agent_simulation.inference.local.qwen import QwenLocal


def fingerprint(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False))


def collect(session, cfg, output):
    rng = np.random.default_rng(cfg["seed"])
    obs, actions, rewards, terminals, refs = [], [], [], [], []
    for repetition in range(cfg["train_repeats"]):
        for scene, scenes in enumerate(cfg["train_markets"]):
            name = f"collect-{repetition}-{scene}"
            state = session.reset(scenes, name)
            done = False
            while not done:
                action = int(rng.integers(cfg["action_count"]))
                next_state, reward, done, row = session.step(action)
                obs.append(state)
                actions.append(action)
                rewards.append(reward)
                terminals.append(done)
                refs.append(dict(episode=name, round=row["round"]))
                state = next_state
                print(
                    json.dumps(
                        dict(
                            phase="collect",
                            episode=name,
                            round=row["round"],
                            reward=reward,
                            clicked=row["record"]["clicked_item_ids"],
                            purchased=row["record"]["purchased_item_ids"],
                            query=row["record"]["query"],
                            end=row["end_reason"],
                        ),
                        ensure_ascii=False,
                    ),
                    flush=True,
                )
            np.savez_compressed(
                output / "transitions.npz",
                observations=np.asarray(obs),
                actions=np.asarray(actions, dtype=np.int64),
                rewards=np.asarray(rewards, dtype=np.float32),
                terminals=np.asarray(terminals, dtype=np.float32),
            )
            write(output / "transition_refs.json", refs)
    session.close()


def train(cfg, output, device):
    import d3rlpy
    from d3rlpy.algos import DQNConfig
    from d3rlpy.dataset import MDPDataset
    from d3rlpy.constants import ActionSpace
    from d3rlpy.models.encoders import VectorEncoderFactory
    from d3rlpy.logging import FileAdapterFactory

    require(d3rlpy.__version__ == "2.8.1", "Use pinned d3rlpy 2.8.1")
    raw = np.load(output / "transitions.npz")
    dataset = MDPDataset(
        **{k: raw[k] for k in ("observations", "actions", "rewards", "terminals")},
        action_space=ActionSpace.DISCRETE,
        action_size=cfg["action_count"],
    )
    manifest = dict(
        library="d3rlpy",
        version=d3rlpy.__version__,
        source="https://github.com/takuseno/d3rlpy/tree/v2.8.1",
        source_files={
            name: fingerprint(Path(d3rlpy.__file__).parent / name)
            for name in [
                "algos/qlearning/dqn.py",
                "algos/qlearning/torch/dqn_impl.py",
                "algos/qlearning/base.py",
            ]
        },
        dataset_sha256=fingerprint(output / "transitions.npz"),
        transitions=len(raw["actions"]),
        episodes=int(raw["terminals"].sum()),
        action_counts=np.bincount(
            raw["actions"], minlength=cfg["action_count"]
        ).tolist(),
        models={},
    )
    for label, gamma in cfg["gammas"].items():
        d3rlpy.seed(cfg["seed"])
        algorithm = DQNConfig(
            gamma=gamma,
            batch_size=cfg["batch_size"],
            learning_rate=cfg["learning_rate"],
            target_update_interval=cfg["target_update_interval"],
            encoder_factory=VectorEncoderFactory(hidden_units=cfg["hidden_units"]),
        ).create(device=device)
        algorithm.build_with_dataset(dataset)
        module = algorithm.impl.modules.q_funcs
        initial = hashlib.sha256(
            b"".join(
                v.detach().cpu().numpy().tobytes()
                for _, v in sorted(module.state_dict().items())
            )
        ).hexdigest()
        history = algorithm.fit(
            dataset,
            n_steps=cfg["gradient_steps"],
            n_steps_per_epoch=min(250, cfg["gradient_steps"]),
            experiment_name=label,
            with_timestamp=False,
            show_progress=False,
            save_interval=8,
            logger_adapter=FileAdapterFactory(root_dir=str(output / "training")),
        )
        algorithm.save(str(output / (label + ".d3")))
        manifest["models"][label] = dict(
            gamma=gamma,
            initial_weights_sha256=initial,
            gradient_steps=algorithm.grad_step,
            history=history,
        )
        write(output / "training_manifest.json", manifest)
        print(
            json.dumps(
                dict(
                    phase="trained",
                    model=label,
                    steps=algorithm.grad_step,
                    loss=history[-1][1]["loss"],
                )
            ),
            flush=True,
        )
    bandit = SlateBandit(cfg["bandit"])
    predictor = bandit.predictor.initial_state()
    feedback_rows = 0
    for path in sorted(output.glob("collect-*/trajectory.json")):
        for row in json.loads(path.read_text()):
            record = row["record"]
            predictor = bandit.learn_portfolio(
                predictor, record["item_ids"], row["bandit_features"], record
            )
            feedback_rows += 1
    require(feedback_rows == len(raw["actions"]), "Bandit and DQN training data differ")
    write(
        output / "bandit.json",
        dict(
            config=cfg["bandit"],
            predictor=predictor,
            transitions=feedback_rows,
            dataset_sha256=manifest["dataset_sha256"],
        ),
    )
    require(
        len({r["initial_weights_sha256"] for r in manifest["models"].values()}) == 1,
        "Paired initial weights differ",
    )


def evaluate(session, cfg, output, device):
    import d3rlpy

    report = {}
    for label, gamma in [*cfg["gammas"].items(), ("bandit", 0.0)]:
        if label == "bandit":
            saved = json.loads((output / "bandit.json").read_text())
            require(saved["config"] == cfg["bandit"], "Bandit configuration changed")
            algorithm = SlateBandit(saved["config"])
        else:
            algorithm = d3rlpy.load_learnable(
                str(output / (label + ".d3")), device=device
            )
        episodes = []
        for scene, scenes in enumerate(cfg["eval_markets"]):
            state = session.reset(scenes, f"eval-{label}-{scene}")
            done = False
            predictions = []
            while not done:
                if label == "bandit":
                    action, estimates = algorithm.choose_portfolio(
                        saved["predictor"],
                        session.features,
                        session.bank,
                        session.runtime.snapshot()["platform_state"],
                        session.weights,
                    )
                    predictions.append(estimates[action]["expected_reward"])
                else:
                    action = int(algorithm.predict(state[None])[0])
                    predictions.append(
                        float(
                            algorithm.predict_value(state[None], np.array([action]))[0]
                        )
                    )
                state, reward, done, row = session.step(action)
                print(
                    json.dumps(
                        dict(
                            phase="eval",
                            model=label,
                            scene=scene,
                            round=row["round"],
                            reward=reward,
                            query=row["record"]["query"],
                            clicked=row["record"]["clicked_item_ids"],
                            purchased=row["record"]["purchased_item_ids"],
                            end=row["end_reason"],
                        ),
                        ensure_ascii=False,
                    ),
                    flush=True,
                )
            records = [r["record"] for r in session.rows]
            common_return = sum(
                (0.9**t) * r["weighted_reward"] for t, r in enumerate(records)
            )
            own_return = sum(
                (gamma**t) * r["weighted_reward"] for t, r in enumerate(records)
            )
            episodes.append(
                dict(
                    initial_scenes=scenes,
                    metrics=summarize_slates(records),
                    return_gamma_09=common_return,
                    undiscounted_return=sum(r["weighted_reward"] for r in records),
                    predicted_initial_value=predictions[0],
                    observed_own_gamma_return=own_return,
                    value_predictions=predictions,
                    end_reason=session.rows[-1]["end_reason"],
                    records=records,
                )
            )
            report[label] = episodes
            write(output / "comparison.json", report)
    session.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--config", type=Path, default=Path("configs/slate_value_pilot.json")
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--phase", choices=["all", "collect", "train", "evaluate"], default="all"
    )
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    cfg = json.loads(args.config.read_text())
    require(cfg["schema"] == "slate-market-pilot-v2", "Unknown experiment config")
    args.output.mkdir(parents=True, exist_ok=True)
    frozen = args.output / "config.json"
    if frozen.exists():
        require(
            json.loads(frozen.read_text()) == cfg, "Experiment configuration changed"
        )
    else:
        write(frozen, cfg)
    session = None
    with closing(Catalog(cfg["catalog"])) as catalog:
        if args.phase in ("all", "collect", "evaluate"):
            pipeline = load_pipeline(cfg["assets"])
            market = load_market_scope(cfg["market_scope"], catalog, cfg["cutoff"])
            model = QwenLocal(
                cfg["model"],
                revision="local",
                device=args.device,
                dtype="bfloat16",
                max_new_tokens=cfg["max_new_tokens"],
            )
            data = DataRepository(catalog.connection, catalog.config, cfg["cutoff"])
            weights = cfg["reward_weights"]
            session = SlateMarketCycle(
                root=args.output,
                data=data,
                catalog=catalog,
                market_ids=sorted(market),
                pipeline=pipeline,
                model=model,
                weights=weights,
                profile=cfg["profile"],
                horizon=cfg["horizon"],
                top_k=cfg["top_k"],
                candidate_size=cfg["candidate_size"],
                action_count=cfg["action_count"],
                active_sellers=cfg["active_sellers"],
                seller_price_batch_size=cfg["seller_price_batch_size"],
            )
        try:
            if args.phase in ("all", "collect"):
                collect(session, cfg, args.output)
            if args.phase in ("all", "train"):
                train(cfg, args.output, args.device)
            if args.phase in ("all", "evaluate"):
                evaluate(session, cfg, args.output, args.device)
        finally:
            if session is not None:
                session.close()


if __name__ == "__main__":
    main()
