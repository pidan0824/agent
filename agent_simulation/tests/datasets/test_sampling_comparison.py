"""Parent-level sampling comparison metrics and visible, resumable failures."""
import asyncio
from copy import deepcopy
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock

from experiments.sampling_comparison import aggregate,paired_interval,predict
from agent_simulation.inference.client import ModelOutputError


def response(case_id,index=0,count=1,target=None):
    target=target or dict(clicked_item_ids=[1,2],purchased_item_ids=[2])
    return dict(case_id=case_id,stage='response',source_request_id='parent',
                batch_index=index,batch_count=count,source_response_target=target)


def record(case_id,clicks=(),purchases=(),status='ok'):
    return dict(case_id=case_id,status=status,prediction=dict(
        clicked_item_ids=list(clicks),purchased_item_ids=list(purchases)) if status=='ok' else None)


class ComparisonMetricsTests(unittest.TestCase):
    def test_all_exposure_batches_merge_into_one_parent(self):
        cases=[response('a',0,2),response('b',1,2)]
        metrics,parents=aggregate(cases,[record('a',[1]),record('b',[2],[2])])
        self.assertEqual(metrics['response']['scenes'],1)
        self.assertEqual(metrics['response']['complete_action_exact_match_rate'],1)
        self.assertEqual(metrics['response']['multi_item_union_recall'],1)
        self.assertEqual(metrics['response']['purchase_request_miss_rate'],0)
        self.assertEqual(parents['response'][0]['mean_action_f1'],1)

    def test_missing_or_duplicate_batch_is_an_error_not_a_score(self):
        with self.assertRaisesRegex(ValueError,'Incomplete parent'):
            aggregate([response('a',0,2)],[record('a')])
        with self.assertRaisesRegex(ValueError,'Repeated exposure'):
            aggregate([response('a',0,2),response('b',0,2)],[record('a'),record('b')])
        with self.assertRaisesRegex(ValueError,'exactly once'):
            aggregate([response('a')],[record('a'),record('a')])

    def test_one_invalid_child_keeps_whole_parent_in_denominator(self):
        metrics,parents=aggregate([response('a',0,2),response('b',1,2)],
                                 [record('a',[1]),record('b',status='invalid')])
        self.assertEqual(metrics['response']['invalid'],1)
        self.assertEqual(metrics['response']['mean_action_f1'],0)
        self.assertEqual(metrics['response']['multi_item_union_recall'],0)
        self.assertEqual(metrics['response']['purchase_request_miss_rate'],1)

    def test_purchase_implied_click_retains_both_strict_and_compatible_metrics(self):
        target=dict(clicked_item_ids=[],purchased_item_ids=[2])
        metrics,_=aggregate([response('a',target=target)],[record('a',[2],[2])])
        self.assertEqual(metrics['response']['complete_action_exact_match_rate'],0)
        self.assertEqual(metrics['response']['purchase_compatible_match_rate'],1)

    def test_seller_false_change_and_missing_output_remain_separate(self):
        cases=[dict(case_id=str(i),stage='seller',source_request_id=str(i),
                    target={'prices':[dict(item_id=1,price_raw=truth)]},previous_prices={'1':100})
               for i,truth in enumerate([100,100,80])]
        records=[dict(case_id=str(i),status='ok' if value else 'invalid',
                      prediction={'prices':[dict(item_id=1,price_raw=value)]} if value else None)
                 for i,value in enumerate([110,None,80])]
        metrics,_=aggregate(cases,records)
        m=metrics['seller']
        self.assertEqual(m['invalid'],1)
        self.assertEqual(m['false_change_rate'],.5)
        self.assertEqual(m['change_direction_recall'],1)
        self.assertAlmostEqual(m['mean_relative_absolute_error'],.05)

    def test_query_aggregation_includes_shared_semantics_and_failed_mass(self):
        import numpy as np
        from unittest.mock import Mock,patch
        cases=[dict(case_id=str(i),stage="query",source_request_id=str(i),target={"query":"保温杯"}) for i in range(3)]
        rows=[dict(case_id="0",status="ok",prediction={"query":"保温杯"}),
              dict(case_id="1",status="ok",prediction={"query":"保温水杯"}),
              dict(case_id="2",status="invalid",prediction=None)]
        encoder=Mock();encoder.encode_many.return_value=[np.array([.8,.6]),np.array([1.,0.])]
        with patch("agent_simulation.evaluation.query_metrics.bge_encoder",return_value=(encoder,"fixture")):
            metrics,parents=aggregate(cases,rows)
        self.assertAlmostEqual(metrics["query"]["end_to_end_semantic_similarity_mean"],.6)
        self.assertAlmostEqual(metrics["query"]["semantic_similarity_mean_valid_only"],.9)
        self.assertEqual([r["semantic_similarity"] for r in parents["query"]],[1.,.8,0.])

    def test_paired_interval_is_seeded_and_zero_has_no_clear_improvement(self):
        self.assertEqual(paired_interval([0,0,0]),dict(mean=0,low=0,high=0,parents=3))
        self.assertEqual(paired_interval([1,-1,2]),paired_interval([1,-1,2]))


class OutputFailureTests(unittest.IsolatedAsyncioTestCase):
    async def test_request_error_propagates_but_model_error_is_recorded(self):
        client=SimpleNamespace(acomplete=AsyncMock(side_effect=ValueError('bad frozen input')))
        with self.assertRaisesRegex(ValueError,'bad frozen input'):
            await predict(client,{},'task')
        client.acomplete.side_effect=ModelOutputError('truncated',raw_output={'content':'{'})
        reply,prediction,error=await predict(client,{},'task')
        self.assertEqual(reply,{'content':'{'})
        self.assertIsNone(prediction)
        self.assertIn('ModelOutputError',error)

    async def test_malformed_model_json_is_invalid_without_repair(self):
        client=SimpleNamespace(acomplete=AsyncMock(return_value={'role':'assistant','content':'{'}))
        _,prediction,error=await predict(client,{'final_schema':{}},'task')
        self.assertIsNone(prediction)
        self.assertIn('JSONDecodeError',error)



class PairedSelectionTests(unittest.TestCase):
    def test_invalid_customer_baseline_remains_comparable_and_steps_must_match(self):
        import contextlib,io,json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from experiments.sampling_comparison import compare_runs
        from agent_simulation.data.common import sha256
        root=Path(__file__).resolve().parents[3]
        with TemporaryDirectory(dir=root/'tmp') as directory:
            directory=Path(directory);runs=[];candidate=None
            for role in ('customer','seller'):
                for variant in ('zero_shot','natural','coverage-0p1'):
                    out=directory/(role+'-'+variant);out.mkdir();runs.append(out)
                    if role=='customer':
                        cases=[response('c')]
                        records=[record('c',[1,2],[2])] if variant=='coverage-0p1' else [record('c',status='invalid')]
                    else:
                        cases=[dict(case_id='s',stage='seller',source_request_id='s',
                            target={'prices':[dict(item_id=1,price_raw=100)]},previous_prices={'1':100})]
                        records=[dict(case_id='s',status='ok',prediction={'prices':[dict(item_id=1,price_raw=100)]})]
                    metrics,parents=aggregate(cases,records)
                    (out/'parents.json').write_text(json.dumps(parents))
                    (out/'records.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
                    manifest=dict(status='complete',role=role,variant=variant,metrics=metrics,
                        candidate_protocol='weighted-recall-shortlist-v4' if role=='customer' else 'pricing',
                        training_control=None if variant=='zero_shot' else dict(steps=4),
                        cases_sha256='same-dev',population_sampling_sha256='same-population',
                        style='direct',seed=42,temperature=0,max_new_tokens=512,
                        parents_sha256=sha256(out/'parents.json'),records_sha256=sha256(out/'records.jsonl'))
                    (out/'manifest.json').write_text(json.dumps(manifest))
                    if role=='customer' and variant=='coverage-0p1':candidate=out
            args=SimpleNamespace(evaluations=runs,output=directory/'comparison')
            with contextlib.redirect_stdout(io.StringIO()):compare_runs(args)
            report=json.loads((args.output/'manifest.json').read_text())['report']
            self.assertEqual(report['customer']['recommended_variant'],'coverage-0p1')
            self.assertEqual(report['seller']['recommended_variant'],'natural')
            self.assertEqual(report['customer']['simple_reference']['metrics']['mean_action_f1'],0)
            self.assertEqual(report['seller']['simple_reference']['metrics']['mean_relative_absolute_error'],0)
            m=json.loads((candidate/'manifest.json').read_text());m['training_control']['steps']=5
            (candidate/'manifest.json').write_text(json.dumps(m))
            args.output=directory/'different-steps'
            with self.assertRaisesRegex(ValueError,'Training hyperparameters or base differ'):
                compare_runs(args)
            m['training_control']['steps']=4
            m['candidate_protocol']='full_recorded_exposures'
            (candidate/'manifest.json').write_text(json.dumps(m))
            with self.assertRaisesRegex(ValueError,'cannot select shortlist'):
                compare_runs(args)

if __name__=='__main__':unittest.main()
