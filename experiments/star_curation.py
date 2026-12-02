"""Prepare, generate and export the current shared-context official STaR format."""

import argparse
from pathlib import Path

from agent_simulation.data.common import require
from agent_simulation.datasets.customer_scenes import DEFAULT_SHORTLIST_RELEASE
from agent_simulation.datasets.seller_selection import DEFAULT_SELLER_POOL, DEFAULT_SELLER_EVALUATION
from experiments.star_official import run, export


def prepare(args):
    from experiments.shared_context import prepare_shared
    require(0 < args.max_new_tokens < args.context_limit, "Invalid context/output budget")
    return prepare_shared(args)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare", help="Freeze current public contexts; no inference")
    p.add_argument("--customer", type=Path, default=DEFAULT_SHORTLIST_RELEASE)
    p.add_argument("--seller-pool", type=Path, default=DEFAULT_SELLER_POOL)
    p.add_argument("--seller-evaluation", type=Path, default=DEFAULT_SELLER_EVALUATION)
    p.add_argument("--catalog", type=Path, default=Path("data/kuaisearch/lite/source/catalog"))
    p.add_argument("--tokenizer", default="models/Qwen3-32B")
    p.add_argument("--response-match-policy", choices=("exact", "purchase_compatible"),
                   default="purchase_compatible")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--context-limit", type=int, default=32768)
    p.add_argument("--output", type=Path, required=True)
    p.set_defaults(function=prepare)
    p = sub.add_parser("run", help="Official blind generation and label-conditioned fallback")
    p.add_argument("--release", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--url", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--timeout", type=float, default=180)
    p.add_argument("--resume", action="store_true")
    p.set_defaults(function=run)
    p = sub.add_parser("export", help="Replay current records and export SFT with generation provenance")
    p.add_argument("--release", type=Path, required=True)
    p.add_argument("--records", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.set_defaults(function=export)
    return parser


def main():
    args = build_parser().parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
