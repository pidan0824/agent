import duckdb
from agent_simulation.datasets.seller_selection import rank_population


def test_last_valid_strict_prior_and_all_directions(tmp_path):
    c=duckdb.connect()
    c.execute('''CREATE TABLE seller_history(seller_id BIGINT,item_id BIGINT,time_index BIGINT,
      price_raw DOUBLE,price_status VARCHAR,click_records BIGINT,purchase_records BIGINT,category_level3_name VARCHAR)''')
    c.execute("INSERT INTO seller_history VALUES (1,1,10,100,'observed',1,0,'tea'),(1,1,15,NULL,'invalid_price',0,0,'tea'),(1,1,20,50,'observed',0,0,'tea'),(2,2,10,100,'observed',0,1,'tea'),(3,3,10,100,'observed',0,0,'tea')")
    c.execute('''CREATE TABLE labels(sample_id VARCHAR,split VARCHAR,seller_id BIGINT,item_id BIGINT,
      history_cutoff_exclusive BIGINT,target_price_raw DOUBLE)''')
    c.execute("INSERT INTO labels VALUES ('a','train',1,1,20,80),('b','train',2,2,20,100),('c','train',3,3,20,120),('d','train',4,4,20,20)")
    path=tmp_path/'labels.parquet';c.execute('COPY labels TO ?',[str(path)])
    report=rank_population(c,path,per_stratum=1)
    assert report['population']==4 and report['eligible']==3 and report['selected']==3
    assert report['exclusions']==[{'exclusion_reason':'missing_prior_quote','n':1}]
    assert c.execute("SELECT previous_time,previous_price_raw,direction FROM seller_selection WHERE sample_id='a'").fetchone()==(10,100,'down')
    assert {v[0] for v in c.execute('SELECT direction FROM seller_selection').fetchall()}=={'keep','up','down'}


import unittest
from tempfile import TemporaryDirectory
from pathlib import Path


class SellerSelectionTests(unittest.TestCase):
    def test_historical_boundary(self):
        with TemporaryDirectory() as tmp:
            test_last_valid_strict_prior_and_all_directions(Path(tmp))

class SellerPoolContractTests(unittest.TestCase):
    def test_pool_reader_and_current_cli_defaults(self):
        import json
        from agent_simulation.data.common import sha256
        from agent_simulation.datasets.seller_selection import candidate_cases, DEFAULT_SELLER_POOL, DEFAULT_SELLER_EVALUATION
        from experiments.star_curation import build_parser
        with TemporaryDirectory() as directory:
            root = Path(directory)
            with duckdb.connect() as con:
                con.execute("COPY (SELECT 1 seller_id,2 item_id,20 history_cutoff_exclusive,80.0 target_price_raw,'down' stratum,'train' split) TO ?", [str(root/'selected.parquet')])
            manifest = dict(schema="seller-train-scene-selection-v2", catalog_manifest_sha256="catalog",
                            selected_sha256=sha256(root/'selected.parquet'), labels_sha256="labels", selected=1)
            (root/'manifest.json').write_text(json.dumps(manifest))
            row, = candidate_cases(root, "catalog")
            self.assertEqual(row["target"], {"prices":[{"item_id":2,"price_raw":80.0}]})
            self.assertEqual(row["history_cutoff_exclusive"], 20)
            self.assertEqual(row["partition"], "fit")
            self.assertNotIn("context", row)
            with self.assertRaisesRegex(ValueError, "catalog differs"):
                candidate_cases(root, "other")
        args = build_parser().parse_args(["prepare", "--output", "unused"])
        self.assertEqual(args.seller_pool, DEFAULT_SELLER_POOL)
        self.assertEqual(args.seller_evaluation, DEFAULT_SELLER_EVALUATION)
