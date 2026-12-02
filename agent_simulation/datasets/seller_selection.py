"""Select diverse Seller Train labels before expensive context construction.

Uses the complete label pool. Last valid quotes are strictly earlier than target
time. Direction/magnitude stratify training only; public context is unchanged.
"""
import argparse
import json
from pathlib import Path
from contextlib import closing

from agent_simulation.data.catalog import Catalog
from agent_simulation.data.common import literal, sha256
from agent_simulation.datasets.selection_policy import load_policy, capped_allocation


def rank_population(c, labels, *, per_stratum=100, seed=42, budget=None, direction_weights=None, redistribute=True):
    if per_stratum < 1:
        raise ValueError('per_stratum must be positive')
    if budget is not None and (type(budget) is not int or budget<0):
        raise ValueError('budget must be a nonnegative integer')
    labels_sql = literal(labels)
    n, ids, other = c.execute(f"SELECT count(*),count(distinct sample_id),count(*) FILTER(WHERE split IS DISTINCT FROM 'train') FROM read_parquet({labels_sql})").fetchone()
    if not n or n != ids or other:
        raise ValueError('Expected unique nonempty Train labels')
    c.execute(f'''CREATE TEMP TABLE seller_selection_features AS
        WITH prior AS (
          SELECT l.*,h.time_index previous_time,h.price_raw previous_price_raw,
                 h.click_records,h.purchase_records,h.category_level3_name
          FROM read_parquet({labels_sql}) l ASOF LEFT JOIN
          (SELECT seller_id,item_id,time_index,price_raw,click_records,purchase_records,category_level3_name
           FROM seller_history WHERE price_status='observed' AND isfinite(price_raw) AND price_raw>0) h
          ON l.seller_id=h.seller_id AND l.item_id=h.item_id AND l.history_cutoff_exclusive>h.time_index
        ), features AS (
          SELECT *, CASE WHEN previous_time IS NULL THEN 'missing_prior_quote'
                         WHEN NOT isfinite(target_price_raw) OR target_price_raw<=0 OR target_price_raw IS NULL
                              THEN 'invalid_target' END exclusion_reason,
            CASE WHEN target_price_raw=previous_price_raw THEN 'keep'
                 WHEN target_price_raw>previous_price_raw THEN 'up' ELSE 'down' END direction,
            abs(target_price_raw/previous_price_raw-1) relative_change,
            CASE WHEN purchase_records>0 THEN 'purchase' WHEN click_records>0 THEN 'click' ELSE 'exposure_only' END prior_activity,
            sha256(sample_id||':{int(seed)}') selection_hash FROM prior
        ) SELECT *,direction||':'||CASE WHEN relative_change=0 THEN 'same'
                  WHEN relative_change<=0.05 THEN 'small' WHEN relative_change<=0.5 THEN 'medium' ELSE 'large' END
                  ||':'||prior_activity stratum FROM features''')
    # Sort narrow IDs one stratum at a time; sorting every wide input row in
    # three simultaneous windows needlessly multiplies memory on full Lite.
    c.execute('CREATE TEMP TABLE seller_selected_ids(sample_id VARCHAR,scene_rank BIGINT)')
    populations=dict(c.execute('SELECT stratum,count(*) FROM seller_selection_features WHERE exclusion_reason IS NULL GROUP BY 1').fetchall())
    quotas={s:min(per_stratum,n) for s,n in populations.items()}
    allocation=None
    if budget is not None:
        shares=direction_weights or {'keep':.4,'up':.3,'down':.3,'other':0}
        capacities={d:sum(n for s,n in populations.items() if s.split(':')[0]==d) for d in shares}
        desired,allocated=capped_allocation(budget,shares,capacities,redistribute=redistribute)
        quotas={s:0 for s in populations}
        for direction,n in allocated.items():
            children={s:count for s,count in populations.items() if s.split(':')[0]==direction}
            if children:
                _,within=capped_allocation(n,{s:1 for s in children},children,redistribute=redistribute)
                quotas.update(within)
        allocation=dict(budget=budget,direction_targets=desired,
                        direction_actual={d:sum(q for s,q in quotas.items() if s.split(':')[0]==d) for d in shares},
                        stratum_quotas=quotas,unfilled=budget-sum(quotas.values()))
    for stratum,quota in sorted(quotas.items()):
        if not quota:continue
        c.execute(f'''INSERT INTO seller_selected_ids WITH item_ranked AS (
          SELECT sample_id,seller_id,item_id,selection_hash,
                 row_number() OVER(PARTITION BY seller_id,item_id ORDER BY selection_hash) item_rank
          FROM seller_selection_features WHERE exclusion_reason IS NULL AND stratum=?
        ), actor_ranked AS (
          SELECT *,row_number() OVER(PARTITION BY seller_id ORDER BY item_rank,selection_hash) actor_rank FROM item_ranked
        ) SELECT sample_id,row_number() OVER(ORDER BY actor_rank,item_rank,selection_hash) scene_rank
          FROM actor_ranked ORDER BY actor_rank,item_rank,selection_hash LIMIT {int(quota)}''',[stratum])
    c.execute('''CREATE TEMP TABLE seller_selection AS SELECT f.*,s.scene_rank,true selected
                 FROM seller_selection_features f JOIN seller_selected_ids s USING(sample_id)''')
    def rows(sql):
        r=c.execute(sql);return [dict(zip([x[0] for x in r.description],v)) for v in r.fetchall()]
    return dict(population=c.execute('SELECT count(*) FROM seller_selection_features').fetchone()[0], allocation=allocation,
                eligible=c.execute('SELECT count(*) FROM seller_selection_features WHERE exclusion_reason IS NULL').fetchone()[0],
                selected=c.execute('SELECT count(*) FROM seller_selection WHERE selected').fetchone()[0],
                exclusions=rows('SELECT exclusion_reason,count(*) n FROM seller_selection_features WHERE exclusion_reason IS NOT NULL GROUP BY 1'),
                strata=rows('''SELECT f.stratum,count(*) population,count(s.sample_id) selected FROM seller_selection_features f
                               LEFT JOIN seller_selected_ids s USING(sample_id) WHERE f.exclusion_reason IS NULL GROUP BY 1 ORDER BY 1'''))



DEFAULT_SELLER_POOL = Path("result/seller-candidates-v2")
DEFAULT_SELLER_EVALUATION = Path("result/seller-evaluation-v1/cases.jsonl")


def candidate_cases(directory, catalog_manifest_sha256):
    """Read selected Train labels directly; context is built by the shared builder."""
    import duckdb
    from agent_simulation.data.common import require
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text())
    selected = directory / "selected.parquet"
    require(manifest["schema"] == "seller-train-scene-selection-v2",
            "Expected configured Seller candidate pool")
    require(manifest["catalog_manifest_sha256"] == catalog_manifest_sha256,
            "Seller candidate catalog differs")
    require(manifest["selected_sha256"] == sha256(selected), "Seller candidate pool changed")
    with closing(duckdb.connect()) as con:
        values = con.execute(
            "SELECT seller_id,item_id,history_cutoff_exclusive,target_price_raw,stratum,split "
            "FROM read_parquet(?) ORDER BY seller_id,item_id,history_cutoff_exclusive",
            [str(selected)]).fetchall()
    result = []
    for seller, item, cutoff, price, stratum, split in values:
        require(split == "train", "Seller candidate must be Train")
        case_id = f"seller:{seller}:{item}:{cutoff}"
        result.append(dict(case_id=case_id, role="seller", stage="seller", actor_id=seller,
            source_request_id=case_id, source_split=split, partition="fit", stratum=stratum,
            history_cutoff_exclusive=cutoff, target={"prices":[{"item_id":item,"price_raw":price}]},
            dataset_manifest_sha256=manifest["labels_sha256"]))
    require(len(result) == manifest["selected"] and len({c["case_id"] for c in result}) == len(result),
            "Seller candidate count or identity differs")
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',type=Path,default=Path('result/lite-full-training-20261126/sft'))
    p.add_argument('--catalog',type=Path,default=Path('data/kuaisearch/lite/source/catalog'))
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--config',type=Path)
    modes=p.add_mutually_exclusive_group()
    modes.add_argument('--per-stratum',type=int,help='Legacy equal-stratum caps instead of configured direction shares')
    modes.add_argument('--budget',type=int,help='Override configured Seller candidate budget')
    p.add_argument('--seed',type=int)
    args=p.parse_args()
    policy=load_policy(args.config)
    seed=policy['seed'] if args.seed is None else args.seed
    budget=(policy['candidate_pool']['seller_budget'] if args.budget is None else args.budget) if args.per_stratum is None else None
    from agent_simulation.data.releases import new_directory
    out=new_directory(args.output)
    labels=args.dataset/'seller/train/labels.parquet'
    release=json.loads((args.dataset/'manifest.json').read_text())
    if not release.get('complete_label_pools') or release['catalog_manifest_sha256'] != sha256(args.catalog/'manifest.json'):
        raise ValueError('Expected matching complete label release and catalog')
    with closing(Catalog(args.catalog)) as cat:
        c=cat.connection;c.execute('SET threads=1');c.execute("SET memory_limit='4GB'")
        c.execute('SET preserve_insertion_order=false')
        c.execute(f'SET temp_directory={literal(out/"duckdb-temp")}')
        # Verify complete Train identity, not just its row count.
        mismatch=c.execute(f'''SELECT count(*) FROM (
          (SELECT seller_id,item_id,history_cutoff_exclusive FROM read_parquet({literal(labels)})
           EXCEPT SELECT seller_id,item_id,time_index FROM seller_targets WHERE assigned_split='train')
          UNION ALL
          (SELECT seller_id,item_id,time_index FROM seller_targets WHERE assigned_split='train'
           EXCEPT SELECT seller_id,item_id,history_cutoff_exclusive FROM read_parquet({literal(labels)})))''').fetchone()[0]
        if mismatch:raise ValueError('Labels differ from complete official Train membership')
        report=rank_population(c,labels,per_stratum=args.per_stratum if args.per_stratum is not None else 100,seed=seed,
                               budget=budget,direction_weights=policy['stages']['seller']['scenes'],redistribute=policy['shortfall']=='redistribute')
        c.execute(f'COPY (SELECT * FROM seller_selection WHERE selected ORDER BY stratum,scene_rank) TO {literal(out/"selected.parquet")} (FORMAT PARQUET,COMPRESSION ZSTD)')
        report.update(schema='seller-train-scene-selection-v2',seed=seed,per_stratum=args.per_stratum,selection_policy=policy,
                      population_scope='complete_official_train',labels_sha256=sha256(labels),
                      catalog_manifest_sha256=release['catalog_manifest_sha256'],
                      selected_sha256=sha256(out/'selected.parquet'),source_sha256=sha256(Path(__file__)),
                      allocation_source_sha256=sha256(Path(__file__).with_name('selection_policy.py')),
                      ranking='Diverse sellers and products within direction, magnitude and prior activity strata',
                      scope='Context construction candidates; no causal or rationale-quality claim')
        (out/'manifest.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(report,ensure_ascii=False))


if __name__=='__main__':main()
