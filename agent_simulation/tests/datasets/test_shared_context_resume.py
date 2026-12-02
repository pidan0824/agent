"""Interrupted context preparation reuses completed raw reads and parent records."""
import contextlib,io,json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from agent_simulation.data.common import sha256
from agent_simulation.datasets.selection_policy import load_policy
from agent_simulation.tests.fixtures import TokenizerFixture
from experiments.shared_context import prepare_shared


class ContextResumeTests(unittest.TestCase):
    def test_resume_reuses_raw_requests_and_recovers_an_interrupted_parent_line(self):
        root=Path(__file__).resolve().parents[3]
        with TemporaryDirectory(dir=root/'tmp') as directory:
            directory=Path(directory)
            for name in ('sampling','catalog'):
                (directory/name).mkdir();(directory/name/'manifest.json').write_text('{}')
            args=SimpleNamespace(output=directory/'contexts',sampling_release=directory/'sampling',
                catalog=directory/'catalog',tokenizer='fixture',max_new_tokens=512,context_limit=32768,
                response_match_policy='purchase_compatible',recall_policy=None,partitions=['fit'])
            rows=[dict(stage='query',parent_id=str(i),partition='fit',sampling_component='natural') for i in (1,2)]
            sampling=dict(policy=load_policy(),sources={str(args.catalog/'manifest.json'):sha256(args.catalog/'manifest.json')},
                          variants={'natural':{}},default_variant='natural')
            calls=[]
            class CatalogFixture:
                def request(self,pid,**kwargs):
                    calls.append(pid)
                    if calls==[1,2]:raise RuntimeError('interrupted read')
                    return dict(session_id=pid)
                def close(self):pass
            def build(catalog,raw,**kwargs):
                return [dict(case_id='query:'+str(raw['session_id']),stage='query',partition=kwargs['partition'],
                             student_request={'messages':[{'role':'user','content':'request'}]})]
            with contextlib.ExitStack() as stack:
                stack.enter_context(patch('experiments.shared_context.load_sampling',return_value=({'natural':rows},sampling)))
                stack.enter_context(patch('experiments.shared_context.load_tokenizer',return_value=TokenizerFixture()))
                stack.enter_context(patch('experiments.shared_context.load_recall_policy',return_value={}))
                stack.enter_context(patch('experiments.shared_context.Catalog',return_value=CatalogFixture()))
                stack.enter_context(patch('experiments.shared_context.customer_parent_cases',side_effect=build))
                stack.enter_context(patch('experiments.shared_context.request_for',side_effect=lambda c,mode:c['student_request']))
                stack.enter_context(patch('experiments.shared_context.describe',return_value={'scene':'query','decision_information':{'usable':True,'reasons':[]}}))
                stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
                with self.assertRaisesRegex(RuntimeError,'interrupted read'):prepare_shared(args)
                journal=args.output.with_name(args.output.name+'.work')/'parents.jsonl'
                with journal.open('ab') as stream:stream.write(b'{"task_id":')
                prepare_shared(args)
                self.assertEqual(calls,[1,2,2])
                release=json.loads((args.output/'manifest.json').read_text())
                self.assertEqual(release['releases']['natural']['parents'],2)
                self.assertEqual(len(journal.read_text().splitlines()),2)
                with self.assertRaisesRegex(ValueError,'Release already exists'):prepare_shared(args)


    def test_fit_and_dev_build_shortlists_independently(self):
        root=Path(__file__).resolve().parents[3]
        with TemporaryDirectory(dir=root/'tmp') as directory:
            directory=Path(directory)
            for name in ('sampling','catalog'):
                (directory/name).mkdir();(directory/name/'manifest.json').write_text('{}')
            args=SimpleNamespace(output=directory/'contexts',sampling_release=directory/'sampling',
                catalog=directory/'catalog',tokenizer='fixture',max_new_tokens=512,context_limit=32768,
                response_match_policy='purchase_compatible',recall_policy=None,partitions=['fit','dev'])
            groups={name:[dict(stage='response',parent_id=str(pid),partition=partition,
                              sampling_component='natural')]
                    for name,pid,partition in [('natural',1,'fit'),('dev',2,'dev')]}
            sampling=dict(policy=load_policy(),sources={str(args.catalog/'manifest.json'):sha256(args.catalog/'manifest.json')},
                          variants={'natural':{}},default_variant='natural')
            class CatalogFixture:
                def request(self,pid,**kwargs):return dict(session_id=pid)
                def close(self):pass
            def scenes(catalog,requests,encoder,**kwargs):
                return [dict(request=r,response_scenes=[dict(request=r,candidate={'parent':r['session_id']})])
                        for r in requests],[]
            seen=[]
            def build(catalog,raw,**kwargs):
                seen.append((kwargs['partition'],kwargs['candidate']))
                return [dict(case_id='response:'+str(raw['session_id']),stage='response',partition=kwargs['partition'],
                             student_request={'messages':[{'role':'user','content':'request'}]})]
            with contextlib.ExitStack() as stack:
                stack.enter_context(patch('experiments.shared_context.load_sampling',return_value=(groups,sampling)))
                stack.enter_context(patch('experiments.shared_context.load_tokenizer',return_value=TokenizerFixture()))
                stack.enter_context(patch('experiments.shared_context.load_recall_policy',return_value={}))
                stack.enter_context(patch('experiments.shared_context.Catalog',return_value=CatalogFixture()))
                stack.enter_context(patch('agent_simulation.agents.retrieval.bge_encoder.bge_encoder',return_value=(object(),None)))
                prepare=stack.enter_context(patch('experiments.shared_context.prepare_scenes',side_effect=scenes))
                stack.enter_context(patch('experiments.shared_context.customer_parent_cases',side_effect=build))
                stack.enter_context(patch('experiments.shared_context.request_for',side_effect=lambda c,mode:c['student_request']))
                stack.enter_context(patch('experiments.shared_context.describe',return_value={'scene':'query','decision_information':{'usable':True,'reasons':[]}}))
                stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
                prepare_shared(args)
            self.assertEqual(seen,[('fit',{'parent':1}),('dev',{'parent':2})])
            self.assertEqual([[r['session_id'] for r in c.args[1]] for c in prepare.call_args_list],[[1],[2]])
            from agent_simulation.datasets.customer_candidate_sampling import MIXED_SHORTLIST
            self.assertTrue(all(c.kwargs['candidate_protocol']==MIXED_SHORTLIST for c in prepare.call_args_list))
            for name in groups:
                manifest=json.loads((args.output/name/'manifest.json').read_text())
                self.assertEqual(manifest['candidate_protocol'],MIXED_SHORTLIST)

if __name__=='__main__':unittest.main()
