"""Population sampling invariants, including temporal boundaries and rare-pool exhaustion."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import duckdb
from agent_simulation.datasets.population_sampling import build_populations, sample_parents, population_summary
from agent_simulation.datasets.selection_policy import load_policy
from experiments.star_curation import build_parser


class PopulationSamplingTests(unittest.TestCase):
    def setUp(self):
        self.con=duckdb.connect()
        self.con.execute("""CREATE TABLE candidates(parent_id VARCHAR,actor_id BIGINT,
            history_cutoff_exclusive BIGINT,scene VARCHAR,sampling_scene VARCHAR,exclusion_reason VARCHAR)""")
        self.con.executemany('INSERT INTO candidates VALUES (?,?,?,?,?,?)',
            [(str(i),i%7,i,'purchase' if i%5==0 else 'none','multi_item' if i%5==0 else 'none',None) for i in range(1,301)])

    def tearDown(self):
        self.con.close()

    def draw(self,**kw):
        args=dict(stage='response',partition='fit',interval=(1,100),budget=40,seed=42)
        args.update(kw)
        return sample_parents(self.con,'candidates',**args)

    def test_fixed_budget_no_duplicates_and_no_future_parents(self):
        for n in (0,4,12):
            rows,report=self.draw(scene_minimum={'multi_item':n})
            self.assertEqual(len(rows),40)
            self.assertEqual(len({r['parent_id'] for r in rows}),40)
            self.assertTrue(all(r['history_cutoff_exclusive']<=100 for r in rows))
            self.assertGreaterEqual(report['scene_counts'].get('multi_item',0),n)

    def test_natural_order_is_independent_of_storage_order_and_information(self):
        first=self.draw()[0]
        self.con.execute('CREATE TABLE reversed AS SELECT * FROM candidates ORDER BY parent_id DESC')
        self.con.execute('DROP TABLE candidates');self.con.execute('ALTER TABLE reversed RENAME TO candidates')
        self.con.execute("ALTER TABLE candidates ADD COLUMN information_quality VARCHAR DEFAULT 'limited'")
        self.assertEqual(
            [x['parent_id'] for x in first],[x['parent_id'] for x in self.draw()[0]])

    def test_query_and_heldout_do_not_use_response_coverage(self):
        query=self.draw(stage='query')[0]
        self.con.execute("UPDATE candidates SET sampling_scene='other'")
        self.assertEqual([r['parent_id'] for r in query],[r['parent_id'] for r in self.draw(stage='query')[0]])
        with self.assertRaisesRegex(ValueError,'Query'):
            self.draw(stage='query',scene_minimum={'multi_item':4})
        for part,bounds in [('dev',(101,200)),('audit',(201,300))]:
            a=self.draw(partition=part,interval=bounds)[0]
            self.draw(scene_minimum={'multi_item':4})
            self.assertEqual(a,self.draw(partition=part,interval=bounds)[0])
            with self.assertRaisesRegex(ValueError,'Heldout'):
                self.draw(partition=part,interval=bounds,scene_minimum={'multi_item':4})

    def test_coverage_exhaustion_is_visible_and_backfilled_without_duplicates(self):
        self.con.execute("UPDATE candidates SET sampling_scene='none'")
        rows,report=self.draw(scene_minimum={'multi_item':4})
        self.assertEqual(report['scene_shortfalls'],{'multi_item':4})
        self.assertEqual({r['parent_id'] for r in rows},{r['parent_id'] for r in self.draw()[0]})

    def test_budget_larger_than_population_is_not_silent(self):
        with self.assertRaisesRegex(ValueError,'exceeds'):
            self.draw(budget=101)

    def test_missing_time_boundary_is_counted_outside_partitions(self):
        self.con.execute("INSERT INTO candidates VALUES ('missing',1,NULL,'none','none',NULL)")
        report=population_summary(self.con,'candidates',{'fit':(1,100),'dev':(101,200),'audit':(201,300)})
        self.assertEqual(report['source_rows'],301)
        self.assertEqual(report['outside_declared_intervals'],1)

    def test_current_cli_uses_population_release(self):
        args=build_parser().parse_args(['prepare','--output','unused'])
        self.assertEqual(str(args.sampling_release),'result/sft-scene-parents-v3-20261202')
        self.assertFalse(hasattr(args,'seller_pool'))
        self.assertFalse(hasattr(args,'customer'))


class SellerBoundaryTests(unittest.TestCase):
    def test_strict_prior_and_time_intervals(self):
        with TemporaryDirectory() as directory, duckdb.connect() as c:
            root=Path(directory)
            for role in ('customer','seller'):(root/role/'train').mkdir(parents=True)
            c.execute("""CREATE TABLE seller_history(seller_id BIGINT,item_id BIGINT,time_index BIGINT,
                price_raw DOUBLE,price_status VARCHAR)""")
            c.execute("INSERT INTO seller_history VALUES (1,1,10,100,'observed'),(1,1,15,NULL,'invalid'),(1,1,20,50,'observed')")
            c.execute("""COPY (SELECT 's1' sample_id,'train' split,1 seller_id,1 item_id,
                20 history_cutoff_exclusive,80.0 target_price_raw
                UNION ALL SELECT 's2','train',1,1,30,50.0
                UNION ALL SELECT 'missing','train',2,2,20,100.0) TO ?""",[str(root/'seller/train/labels.parquet')])
            c.execute("""COPY (SELECT 1 session_id,1 user_id,'train' split,20 history_cutoff_exclusive,
                '鞋' query_target,[1,2] impressed_item_ids,[1] clicked_item_ids,[]::BIGINT[] purchased_item_ids)
                TO ?""",[str(root/'customer/train/labels.parquet')])
            build_populations(c,root)
            self.assertEqual(c.execute("SELECT previous_time,previous_price_raw,scene FROM seller_population WHERE parent_id='s1'").fetchone(),(10,100,'down'))
            self.assertEqual(c.execute("SELECT exclusion_reason FROM seller_population WHERE parent_id='missing'").fetchone()[0],'missing_prior_quote')
            rows,_=sample_parents(c,'seller_population',stage='seller',partition='fit',interval=(1,20),budget=1,seed=42)
            self.assertEqual([r['parent_id'] for r in rows],['s1'])
