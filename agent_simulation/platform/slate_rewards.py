"""Settled slate rewards and a recoverable export of the transactional audit log."""

import argparse
from contextlib import closing
from copy import deepcopy
import json
from pathlib import Path
import sqlite3
from tempfile import NamedTemporaryFile

from agent_simulation.data.common import require

OBJECTIVES = ("click", "purchase", "diversity", "fairness")
SCHEMA = "slate-reward-v1"


def settled_reward(decision, action):
    """Average the policy's position rewards; substitute observed behavior only.

    Click reward means clicked OR purchased, as in the existing learning labels.
    Diversity is prefix novelty (first item = 1), fairness is the normalized
    exposure-gap gain at display. Exploration is never a realized reward.
    """
    selected = decision["selected"]
    ids = [row["item_id"] for row in selected]
    clicks = set(action["clicked_item_ids"])
    purchases = set(action["purchased_item_ids"])
    views = clicks | purchases
    count = len(ids)
    vector = {
        "click": len(views) / count if count else 0.0,
        "purchase": len(purchases) / count if count else 0.0,
        **{
            name: sum(row["rewards"][name] for row in selected) / count if count else 0.0
            for name in ("diversity", "fairness")
        },
    }
    weights = deepcopy(decision["weights"])
    return dict(
        schema=SCHEMA,
        policy_id=decision["policy_id"],
        profile=decision["profile"],
        weights=weights,
        item_ids=ids,
        seller_ids=[row["seller_id"] for row in selected],
        eligible_sellers=deepcopy(decision["eligible_sellers"]),
        displayed_count=count,
        clicked_item_ids=[i for i in ids if i in clicks],
        purchased_item_ids=[i for i in ids if i in purchases],
        clicked_count=len(clicks),
        viewed_count=len(views),
        purchased_count=len(purchases),
        reward_vector=vector,
        weighted_reward=sum(weights[name] * vector[name] for name in OBJECTIVES),
    )


def export_slate_rewards(db, path):
    """Export committed online-policy responses only; SQLite remains authoritative.

    A failed batch contributes no successful calls. Failed exports leave the
    previous file untouched and can be retried without model inference.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    count = 0
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, prefix="." + path.name + ".", delete=False
        ) as stream:
            temporary = Path(stream.name)
            for call_id, raw in db.execute(
                "SELECT id,result FROM calls WHERE role='customer' "
                "AND name='submit_response' AND error IS NULL ORDER BY id"
            ):
                result = json.loads(raw)
                update = result.get("platform_update")
                if update is None:
                    continue
                record = update.get("slate_reward")
                require(
                    isinstance(record, dict) and record.get("schema") == SCHEMA,
                    f"Settled call {call_id} has no {SCHEMA} record; regenerate with current code",
                )
                stream.write(
                    json.dumps({"call_id": call_id, **record}, ensure_ascii=False, allow_nan=False)
                    + "\n"
                )
                count += 1
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    require(
        args.store.resolve() != args.output.resolve(), "Export must not overwrite the runtime store"
    )
    with closing(sqlite3.connect(args.store.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        count = export_slate_rewards(db, args.output)
    print(json.dumps({"slate_reward_records": count, "output": str(args.output)}))


if __name__ == "__main__":
    main()
