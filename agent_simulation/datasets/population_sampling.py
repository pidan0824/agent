"""Sample complete temporal Train populations before constructing any contexts.

Fit parents cover configurable action scenes, then fill uniformly without replacement.
Query and heldout membership remain hash-uniform. Information screening happens
after public contexts are frozen, without consulting unseen answers.
"""
from collections import Counter
from contextlib import closing
import json
from pathlib import Path

from agent_simulation.data.catalog import Catalog
from agent_simulation.data.common import require, sha256, literal
from agent_simulation.data.releases import published_directory, write_json, write_rows, read_rows
from agent_simulation.datasets.selection_policy import load_policy

DEFAULT_SAMPLING_RELEASE = Path('result/sft-scene-parents-v3-20261202')
PROTOCOL = 'temporal-parent-sampling-v3'


def build_populations(con, dataset):
    customer = literal(Path(dataset) / 'customer/train/labels.parquet')
    seller = literal(Path(dataset) / 'seller/train/labels.parquet')
    con.execute(f"""CREATE TEMP TABLE customer_population AS
        SELECT CAST(session_id AS VARCHAR) parent_id, session_id, user_id actor_id,
               history_cutoff_exclusive, query_target,
               clicked_item_ids, purchased_item_ids, len(impressed_item_ids) exposure_count,
               len(list_distinct(list_concat(clicked_item_ids,purchased_item_ids))) action_count,
               CASE WHEN len(clicked_item_ids)>0 AND len(purchased_item_ids)>0 THEN 'click_purchase'
                    WHEN len(clicked_item_ids)>0 THEN 'click_only'
                    WHEN len(purchased_item_ids)>0 THEN 'purchase_only' ELSE 'no_action' END scene,
               CASE WHEN len(list_distinct(list_concat(clicked_item_ids,purchased_item_ids)))>1 THEN 'multi_item'
                    ELSE scene END sampling_scene,
               CASE WHEN split IS DISTINCT FROM 'train' THEN 'non_train'
                    WHEN query_target IS NULL OR trim(query_target)='' THEN 'missing_query'
                    WHEN len(impressed_item_ids)=0 OR impressed_item_ids IS NULL THEN 'empty_exposure'
                    WHEN clicked_item_ids IS NULL OR purchased_item_ids IS NULL
                         OR NOT list_has_all(impressed_item_ids,clicked_item_ids)
                         OR NOT list_has_all(impressed_item_ids,purchased_item_ids) THEN 'invalid_actions'
                    WHEN len(list_distinct(impressed_item_ids))<>len(impressed_item_ids)
                         OR len(list_distinct(clicked_item_ids))<>len(clicked_item_ids)
                         OR len(list_distinct(purchased_item_ids))<>len(purchased_item_ids) THEN 'duplicate_item_ids'
               END exclusion_reason
        FROM read_parquet({customer})""")
    con.execute(f"""CREATE TEMP TABLE seller_population AS
        WITH prior AS (
            SELECT l.*, h.time_index previous_time, h.price_raw previous_price_raw
            FROM read_parquet({seller}) l ASOF LEFT JOIN
              (SELECT seller_id,item_id,time_index,price_raw FROM seller_history
               WHERE price_status='observed' AND isfinite(price_raw) AND price_raw>0) h
            ON l.seller_id=h.seller_id AND l.item_id=h.item_id AND l.history_cutoff_exclusive>h.time_index
        )
        SELECT sample_id parent_id, seller_id actor_id, item_id, history_cutoff_exclusive,
               target_price_raw, previous_time, previous_price_raw,
               CASE WHEN target_price_raw=previous_price_raw THEN 'keep'
                    WHEN target_price_raw>previous_price_raw THEN 'up' ELSE 'down' END scene,
               scene sampling_scene,
               abs(target_price_raw/previous_price_raw-1) relative_change,
               CASE WHEN split IS DISTINCT FROM 'train' THEN 'non_train'
                    WHEN previous_time IS NULL THEN 'missing_prior_quote'
                    WHEN target_price_raw IS NULL OR NOT isfinite(target_price_raw) OR target_price_raw<=0
                         THEN 'invalid_target' END exclusion_reason
        FROM prior""")
    for table in ('customer_population', 'seller_population'):
        n, unique = con.execute(f'SELECT count(*),count(DISTINCT parent_id) FROM {table}').fetchone()
        require(n > 0 and n == unique, f'Empty or repeated source parents: {table}')


def dict_rows(con, sql, parameters=()):
    cursor = con.execute(sql, parameters)
    names = [d[0] for d in cursor.description]
    return [dict(zip(names, row)) for row in cursor.fetchall()]


def population_summary(con, table, intervals):
    result = {}
    for name, (lo, hi) in intervals.items():
        groups = dict_rows(con, f"""SELECT scene,count(*) n
            FROM {table} WHERE history_cutoff_exclusive BETWEEN ? AND ? AND exclusion_reason IS NULL
            GROUP BY scene ORDER BY scene""", [lo, hi])
        excluded = dict(con.execute(f"""SELECT exclusion_reason,count(*) FROM {table}
            WHERE history_cutoff_exclusive BETWEEN ? AND ? AND exclusion_reason IS NOT NULL
            GROUP BY exclusion_reason""", [lo, hi]).fetchall())
        result[name] = dict(eligible=sum(x['n'] for x in groups), scenes=groups, exclusions=excluded)
    low, high = intervals['fit'][0], intervals['audit'][1]
    result['outside_declared_intervals'] = con.execute(
        f'SELECT count(*) FROM {table} WHERE history_cutoff_exclusive IS NULL OR history_cutoff_exclusive NOT BETWEEN ? AND ?', [low, high]).fetchone()[0]
    result['source_rows'] = con.execute(f'SELECT count(*) FROM {table}').fetchone()[0]
    return result


def sample_parents(con, table, *, stage, partition, interval, budget, seed, scene_minimum=None):
    minimum=scene_minimum or {}
    require(not minimum or partition=='fit', 'Heldout must use natural sampling')
    require(not minimum or stage!='query', 'Query sampling cannot use unseen response labels')
    require(sum(minimum.values())<=budget, 'Scene minimums exceed budget')
    lo,hi=interval
    namespace='seller' if stage=='seller' else 'customer'
    eligible=f'exclusion_reason IS NULL AND history_cutoff_exclusive BETWEEN {int(lo)} AND {int(hi)}'
    salt=literal(f'{seed}:{partition}:{namespace}:natural:')
    natural=dict_rows(con,f"""SELECT * FROM {table} WHERE {eligible}
        ORDER BY sha256({salt}||parent_id),parent_id LIMIT {int(budget)}""")
    require(len(natural)==budget,f'{stage}/{partition}: budget {budget} exceeds eligible population {len(natural)}')
    kept=[];shortfalls={}
    for scene,n in sorted(minimum.items()):
        rows=dict_rows(con,f"""SELECT * FROM {table} WHERE {eligible} AND sampling_scene=?
            ORDER BY sha256({salt}||parent_id),parent_id LIMIT {int(n)}""",[scene])
        kept.extend(dict(r,sampling_component='scene_minimum') for r in rows)
        if len(rows)<n:shortfalls[scene]=n-len(rows)
    ids={r['parent_id'] for r in kept}
    for row in natural:
        if len(kept)==budget:break
        if row['parent_id'] not in ids:
            kept.append(dict(row,sampling_component='uniform_remainder'));ids.add(row['parent_id'])
    require(len(kept)==budget and len(ids)==budget,'Parent sampling lost uniqueness or budget')
    for row in kept:row.update(stage=stage,partition=partition,source_split='train')
    report=dict(stage=stage,partition=partition,budget=budget,scene_minimum=minimum,
                scene_shortfalls=shortfalls,scene_counts=dict(Counter(x['sampling_scene'] for x in kept)),
                action_scene_counts=dict(Counter(x['scene'] for x in kept)),
                unique_actors=len({x['actor_id'] for x in kept}))
    return kept,report


def prepare_population(args):
    policy = load_policy(args.config)
    dataset = Path(args.dataset)
    source = json.loads((dataset / 'manifest.json').read_text())
    require(source.get('complete_label_pools') and not source.get('time_window_experiment'),
            'Sampling requires complete official Train label pools')
    require(source['catalog_manifest_sha256'] == sha256(args.catalog / 'manifest.json'), 'Catalog identity differs')
    sources = {str(p):sha256(p) for p in (dataset/'manifest.json', dataset/'customer/train/labels.parquet',
               dataset/'seller/train/labels.parquet', args.catalog/'manifest.json')}
    with published_directory(args.output) as out:
        with closing(Catalog(args.catalog)) as catalog:
            con = catalog.connection
            con.execute('SET threads=1')
            con.execute("SET memory_limit='4GB'")
            con.execute("SET preserve_insertion_order=false")
            con.execute(f"SET temp_directory={literal(out/'spill')}")
            build_populations(con, dataset)
            intervals = policy['time_intervals_inclusive']
            population = {role:population_summary(con, role+'_population', intervals) for role in ('customer','seller')}
            # Identity of the complete pools, rather than an earlier selected cohort.
            for role in ('customer','seller'):
                expected = source['counts'][role]['train']
                require(population[role]['source_rows'] == expected, f'Incomplete {role} Train label pool')
                require(population[role]['outside_declared_intervals'] == 0, 'Declared time ranges do not cover Train')
            heldout, reports, files, variants = {}, [], {}, {}
            for part in ('dev','audit'):
                data = []
                for stage,n in policy['evaluation_budget'][part].items():
                    table = ('seller' if stage=='seller' else 'customer')+'_population'
                    rows, report = sample_parents(con,table,stage=stage,partition=part,interval=intervals[part],
                                                 budget=n,seed=policy['seed'])
                    data.extend(rows);reports.append(report)
                filename=part+'.jsonl';write_rows(out/filename,data);files[filename]=sha256(out/filename)
                heldout[part] = filename
            data=[];fit_reports=[]
            for stage,n in policy['fit_budget'].items():
                table=('seller' if stage=='seller' else 'customer')+'_population'
                rows,report=sample_parents(con,table,stage=stage,partition='fit',interval=intervals['fit'],
                    budget=n,seed=policy['seed'],scene_minimum=policy['scene_minimum'][stage])
                data.extend(rows);fit_reports.append(report)
            filename='fit-scene-covered.jsonl';write_rows(out/filename,data);files[filename]=sha256(out/filename)
            variants={'scene-covered':dict(file=filename,reports=fit_reports)}
            write_json(out/'population.json',population)
            write_json(out/'policy.json',policy)
            write_json(out/'manifest.json',dict(protocol=PROTOCOL,policy=policy,sources=sources,files=files,
                population_sha256=sha256(out/'population.json'),variants=variants,heldout=heldout,
                default_variant='scene-covered',
                evaluation_reports=reports,information_quality='Lightweight fit-only screening after freezing public requests; richness tiers diagnostic only',
                sampling='Disjoint scene minimums, then hash-uniform remainder; Query and heldout hash-uniform',
                evaluation='Fixed hash-uniform temporal dev/audit parents; candidate construction is defined by the shared-context release',
                fit_weighting='Equal parent-stage mass; no extra click/purchase loss multipliers in sampling comparison'))
    print(json.dumps(dict(output=str(args.output),population=population,variants=variants),ensure_ascii=False))


def load_sampling(directory):
    directory=Path(directory)
    manifest=json.loads((directory/'manifest.json').read_text())
    require(manifest['protocol']==PROTOCOL,'Expected temporal parent sampling release')
    policy=load_policy(manifest['policy'])
    for name,digest in manifest['files'].items():
        require(sha256(directory/name)==digest, f'Frozen parent membership changed: {name}')
    require(sha256(directory/'population.json')==manifest['population_sha256'],'Population report changed')
    groups={}
    for name,v in manifest['variants'].items():
        groups[name]=read_rows(directory/v['file'])
    for part,name in manifest['heldout'].items():
        groups[part]=read_rows(directory/name)
    for name,rows in groups.items():
        part=name if name in ('dev','audit') else 'fit'
        lo,hi=policy['time_intervals_inclusive'][part]
        require(all(r['partition']==part and r['source_split']=='train' and lo<=r['history_cutoff_exclusive']<=hi for r in rows),
                f'Temporal membership changed: {name}')
        require(len({(r['stage'],r['parent_id']) for r in rows})==len(rows),'Duplicate stage-parent')
    return groups,manifest
