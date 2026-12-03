"""Prepare complete market features using the pinned KuaiSearch encoders.

The scope is an explicit market plus whole active shops and customers' initialized
click history. Existing checkpoints are reused; no SKU is removed to fit an index.
"""

import argparse
from contextlib import closing
import hashlib
import importlib.util
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from agent_simulation.data.catalog import Catalog
from agent_simulation.data.common import require, rows, sha256
from agent_simulation.data.history_records import customer_history_limit
from agent_simulation.platform.pipeline import ASSET_PATH_FIELDS

UPSTREAM_COMMIT = "88a545d6ada3a9a237e2b231b3321ddb83deb0a2"
UPSTREAM_HASHES = {
    "recall/dpr/getemb.py": "80bf81e6eafe7e567ac0abf27045b3cbff1b1b51a02ce4cdc5f2d507429a9cbb",
    "ranking/data/process.py": "3544956e23e2295204e85b0fe632222629d269bba213b080df19852c296f48ba",
}


def scope(catalog, sellers, customers, cutoff, market_item_ids=None):
    market = rows(
        catalog.connection,
        "SELECT DISTINCT item_id,seller_id FROM seller_history "
        "WHERE seller_id IN (SELECT unnest(?)) AND time_index<? ORDER BY item_id",
        [sellers, cutoff],
    )
    require(
        {r["seller_id"] for r in market} == set(sellers),
        "A selected shop has no history before cutoff",
    )
    market_ids = {r["item_id"] for r in market}
    if market_item_ids is not None:
        eligible = rows(
            catalog.connection,
            "SELECT DISTINCT item_id FROM seller_history "
            "WHERE item_id IN (SELECT unnest(?)) AND time_index<? "
            "AND price_status='observed' AND isfinite(price_raw) AND price_raw>0",
            [sorted(market_item_ids), cutoff],
        )
        market_ids.update(r["item_id"] for r in eligible)
    history_ids = set()
    for user in customers:
        history = catalog.customer_history(user, cutoff, customer_history_limit(), "test")
        history_ids.update(
            p["item_id"]
            for e in history["short_term_memory"]["search_history"]
            for p in e["clicked_items"]
        )
    needed = market_ids | history_ids
    products = rows(
        catalog.connection,
        "SELECT * FROM products WHERE item_id IN (SELECT unnest(?)) ORDER BY item_id",
        [sorted(needed)],
    )
    require({p["item_id"] for p in products} == needed, "Required product metadata missing")
    users = rows(
        catalog.connection,
        "SELECT * FROM users WHERE user_id IN (SELECT unnest(?)) ORDER BY user_id",
        [customers],
    )
    require({u["user_id"] for u in users} == set(customers), "Required user profiles missing")
    for user in users:
        require(
            user["gender"] in ("M", "F")
            and user["age_bucket"] in ("0-11", "12-17", "18-23", "24-30", "31-40", "41-49", "50+"),
            f"User {user['user_id']} has unsupported official ranking profile",
        )
    # Preserve original IDs: the pretrained embedding tables use this ID space.
    for row in products:
        for field, upper in (
            ("item_id", 6634119),
            ("category_level1_id", 95),
            ("category_level2_id", 1074),
            ("category_level3_id", 6470),
        ):
            value = row[field]
            require(
                type(value) is int and 0 <= value < upper,
                f"Product {row['item_id']}: invalid pretrained {field}={value}",
            )
    require(
        all(0 < u["user_id"] < 102087 for u in users), "User ID outside pretrained embedding table"
    )
    return products, users, market_ids, history_ids


def upstream_module(root, relative, name):
    """Execute exact pinned upstream source, not a rewritten encoder."""
    path = root / relative
    require(sha256(path) == UPSTREAM_HASHES[relative], "Modified upstream encoder: " + relative)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def merge_vectors(ids, old_path, old_index, new_vectors, new_index, output):
    """Reuse existing rows; missing rows must come from the original encoder."""
    import numpy as np

    old = np.load(old_path, mmap_mode="r")
    require(set(ids) <= old_index.keys() | new_index.keys(), "Missing encoded product")
    result = np.lib.format.open_memmap(
        output, mode="w+", dtype=old.dtype, shape=(len(ids), old.shape[1])
    )
    for row, item in enumerate(ids):
        result[row] = old[old_index[item]] if item in old_index else new_vectors[new_index[item]]
    result.flush()


def build(args):
    require(args.batch_size > 0 and args.cutoff > 0, "Invalid batch size or cutoff")
    require(
        args.sellers or args.market_item_ids is not None, "Specify an independent market or shops"
    )
    require(not args.output.exists(), "Output exists; choose a new resource directory")
    base = args.base_assets.resolve()
    manifest = json.loads(base.read_text())
    require(manifest["schema"] == "kuaisearch-platform-assets-v1", "Unknown asset schema")
    for field in ASSET_PATH_FIELDS:
        manifest[field] = str((base.parent / manifest[field]).resolve())
    require(args.doc_encoder.is_dir(), "Missing trained DPR document encoder")
    import numpy as np

    source_ids = (
        set(map(int, np.load(args.market_item_ids, allow_pickle=False)))
        if args.market_item_ids is not None
        else None
    )
    with closing(Catalog(args.catalog)) as catalog:
        products, users, market, history = scope(
            catalog, args.sellers, args.customers, args.cutoff, source_ids
        )
        catalog_hash = sha256(catalog.directory / "manifest.json")
    # Both upstream scripts respect these explicit devices.
    if args.device == "cpu":
        os.environ["ACCELERATE_USE_CPU"] = "true"
    from transformers import AutoModel, AutoTokenizer

    recall = upstream_module(args.upstream, "recall/dpr/getemb.py", "official_dpr_getemb")
    ranking = upstream_module(args.upstream, "ranking/data/process.py", "official_rank_process")
    ranking.DEVICE = args.device
    ranking.BATCH_SIZE = args.batch_size
    recall_index = {
        int(item): i
        for i, item in enumerate(np.load(manifest["recall_item_ids"], allow_pickle=False))
    }
    ranking_index = {
        int(k): v
        for k, v in json.loads(Path(manifest["ranking_embedding_index"]).read_text()).items()
    }
    id_map = json.loads(Path(manifest["item_id_map"]).read_text())
    require(
        all(int(k) == v for k, v in id_map.items()),
        "Incremental preparation requires original product IDs",
    )
    old_recall, old_index = set(recall_index), set(ranking_index)

    report = dict(
        sellers=sorted(set(args.sellers)),
        market_source_item_count=len(source_ids) if source_ids is not None else None,
        market_source_sha256=sha256(args.market_item_ids) if source_ids is not None else None,
        source_items_without_prior_quote=len(source_ids - market) if source_ids is not None else 0,
        customers=sorted(set(args.customers)),
        cutoff_exclusive=args.cutoff,
        market_products=len(market),
        customer_history_products=len(history),
        prepared_products=len(products),
        old_recall_missing=len(market - old_recall),
        old_ranking_embedding_missing=len((market | history) - old_index),
        upstream_commit=UPSTREAM_COMMIT,
        source_files={
            p: sha256(args.upstream / p)
            for p in ("recall/dpr/getemb.py", "ranking/data/process.py")
        },
        base_manifest_sha256=sha256(base),
        doc_encoder=str(args.doc_encoder.resolve()),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".prepare-platform-", dir=args.output.parent) as tmp:
        dest = Path(tmp)
        for filename, data in (("items.jsonl", products), ("users.jsonl", users)):
            (dest / filename).write_text(
                "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in data)
            )
        missing_recall = [p for p in products if p["item_id"] not in recall_index]
        missing_ranking = [p for p in products if p["item_id"] not in ranking_index]
        with TemporaryDirectory(prefix="new-vectors-", dir=dest) as fresh_dir:
            fresh = Path(fresh_dir)
            new_recall, new_recall_index = None, {}
            if missing_recall:
                corpus = fresh / "items.jsonl"
                corpus.write_text(
                    "".join(json.dumps(p, ensure_ascii=False) + "\n" for p in missing_recall)
                )
                recall.generate_embeddings(
                    SimpleNamespace(
                        pretrained_model_path=str(args.doc_encoder.resolve()),
                        corpus_path=str(corpus),
                        num_docs=len(missing_recall),
                        encoding_batch_size=args.batch_size,
                        output_dir=str(fresh),
                    )
                )
                new_recall = np.load(fresh / "corpus_shard_0.npy", mmap_mode="r")
                new_recall_index = {
                    int(i): j
                    for j, i in enumerate(
                        np.load(fresh / "corpus_shard_0_ids.npy", allow_pickle=False)
                    )
                }
            ids = [p["item_id"] for p in products]
            merge_vectors(
                ids,
                manifest["recall_vectors"],
                recall_index,
                new_recall,
                new_recall_index,
                dest / "corpus_shard_0.npy",
            )
            np.save(dest / "corpus_shard_0_ids.npy", np.array(list(map(str, ids))))
            new_ranking, new_ranking_index = None, {}
            if missing_ranking:
                encoder = manifest["ranking_text_encoder"]
                tokenizer = AutoTokenizer.from_pretrained(encoder, local_files_only=True)
                model = (
                    AutoModel.from_pretrained(encoder, local_files_only=True).to(args.device).eval()
                )
                ranking.encode_and_save(
                    [p["item_title"] for p in missing_ranking],
                    [p["item_id"] for p in missing_ranking],
                    tokenizer,
                    model,
                    str(fresh / "item_title_emb.npy"),
                    str(fresh / "item_id2idx.json"),
                    "Missing market title embeddings",
                )
                del model
                new_ranking = np.load(fresh / "item_title_emb.npy", mmap_mode="r")
                new_ranking_index = {
                    int(k): v
                    for k, v in json.loads((fresh / "item_id2idx.json").read_text()).items()
                }
            merge_vectors(
                ids,
                manifest["ranking_item_vectors"],
                ranking_index,
                new_ranking,
                new_ranking_index,
                dest / "item_title_emb.npy",
            )
            (dest / "item_id2idx.json").write_text(json.dumps({i: j for j, i in enumerate(ids)}))
        report.update(
            encoded_recall_products=len(missing_recall),
            encoded_ranking_products=len(missing_ranking),
        )
        (dest / "market.json").write_text(
            json.dumps(
                {
                    "schema": "market-scope-v1",
                    "cutoff_exclusive": args.cutoff,
                    "catalog_manifest_sha256": catalog_hash,
                    "item_ids": sorted(market),
                    "source": report["market_source_sha256"],
                },
                indent=2,
            )
            + "\n"
        )
        for name, records, key in (
            ("item-map.json", products, "item_id"),
            ("user-map.json", users, "user_id"),
        ):
            (dest / name).write_text(json.dumps({r[key]: r[key] for r in records}))
        ids = set(map(int, np.load(dest / "corpus_shard_0_ids.npy", allow_pickle=False)))
        index = set(map(int, json.loads((dest / "item_id2idx.json").read_text())))
        require(ids == index == market | history, "Prepared resources do not cover full scope")
        report.update(recall_missing=0, ranking_embedding_missing=0)
        manifest.update(
            device=args.device,
            identity=manifest["identity"]
            + ":scope:"
            + hashlib.sha256(json.dumps(report, sort_keys=True).encode()).hexdigest()[:16],
            recall_vectors="corpus_shard_0.npy",
            recall_item_ids="corpus_shard_0_ids.npy",
            ranking_items="items.jsonl",
            ranking_users="users.jsonl",
            ranking_item_vectors="item_title_emb.npy",
            ranking_embedding_index="item_id2idx.json",
            item_id_map="item-map.json",
            user_id_map="user-map.json",
        )
        (dest / "coverage.json").write_text(json.dumps(report, indent=2) + "\n")
        (dest / "assets.json").write_text(json.dumps(manifest, indent=2) + "\n")
        # Publish the complete resource set once. Failed builds leave no usable manifest.
        dest.rename(args.output)
    print(json.dumps(report, indent=2), flush=True)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base-assets", type=Path, required=True)
    p.add_argument("--catalog", type=Path, required=True)
    p.add_argument(
        "--sellers",
        type=int,
        nargs="+",
        default=[],
        help="Active shops whose complete observed inventory is included",
    )
    p.add_argument(
        "--market-item-ids",
        type=Path,
        help="Independent experimental market source: NumPy product IDs",
    )
    p.add_argument("--customers", type=int, nargs="+", required=True)
    p.add_argument("--cutoff", type=int, required=True)
    p.add_argument("--doc-encoder", type=Path, required=True)
    p.add_argument("--upstream", type=Path, default=Path("../references/KuaiSearch"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    return p


if __name__ == "__main__":
    build(parser().parse_args())
