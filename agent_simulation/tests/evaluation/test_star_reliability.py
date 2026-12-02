"""Faults stay distinguishable from model mistakes and releases recover without new inference."""
from copy import deepcopy
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from agent_simulation.evaluation.star_requests import STaRContractError
from agent_simulation.evaluation.star_official import run_round
from agent_simulation.tests.evaluation.test_star_official import case, reply


class ReliabilityTests(unittest.TestCase):
    def test_invalid_later_case_stops_before_any_model_call(self):
        for fault in ('schema', 'policy'):
            bad = case('bad-' + fault)
            if fault == 'schema':
                del bad['student_request']['final_schema']
            else:
                bad['action_match_policy'] = 'typo'
            calls = []
            with self.assertRaises(STaRContractError) as raised:
                run_round([case('good'), bad], lambda *a: calls.append(a))
            self.assertEqual(calls, [])
            self.assertIn(bad['case_id'], str(raised.exception))
            self.assertIsNotNone(raised.exception.__cause__)

    def test_prompt_mismatch_is_integrity_error_not_fallback(self):
        c = case('frozen')
        records = run_round([c], lambda *a: (reply(c['target']), None))['records']
        records[0]['messages'][0]['content'] += 'changed'
        with self.assertRaisesRegex(STaRContractError, 'case=frozen.*mode=blind.*Prompt mismatch'):
            run_round([c], records=records)

    def test_internal_keyerror_is_not_downgraded(self):
        c = case('internal')
        with patch('agent_simulation.evaluation.star_official.parse_answer', side_effect=KeyError('broken parser')):
            with self.assertRaises(KeyError) as raised:
                run_round([c], lambda *a: (reply(c['target']), None))
        self.assertIn('case=internal mode=blind', raised.exception.__notes__[0])

    def test_validator_bug_is_not_a_model_schema_rejection(self):
        from agent_simulation.evaluation.star_official import check_answer
        from agent_simulation.evaluation.star_requests import request_for
        c = case('validator')
        record = dict(generation_mode='blind', messages=request_for(c, 'blind')['messages'] + [reply(c['target'])])
        with patch('agent_simulation.evaluation.star_requests.validate_arguments', side_effect=ValueError('validator bug')):
            with self.assertRaisesRegex(ValueError, 'validator bug'):
                check_answer(c, record)

    def test_transport_failure_resume_keeps_completed_calls(self):
        cases = [case('first'), case('second')]
        journal, calls = [], []
        def first_attempt(request, task):
            calls.append(task)
            if len(calls) == 2:
                raise ConnectionError('service unavailable')
            return reply({'query': '鞋'}), None
        with self.assertRaises(ConnectionError) as raised:
            run_round(cases, first_attempt, append=journal.append)
        self.assertEqual(len(journal), 1)
        self.assertIn('case=second', raised.exception.__notes__[0])
        resumed = []
        def recover(request, task):
            resumed.append(task)
            return reply({'query': '鞋'}), None
        result = run_round(cases, recover, records=journal)
        self.assertEqual(len(resumed), 1)
        self.assertEqual(len(result['selected']), 2)

    def test_export_write_failure_is_atomic_and_can_rerun(self):
        from experiments.star_official import export
        from agent_simulation.data.releases import write_rows
        c = case('export')
        records = run_round([c], lambda *a: (reply(c['target']), None))['records']
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            record_path = root / 'records.jsonl'
            write_rows(record_path, records)
            args = SimpleNamespace(release=root, records=record_path, output=root / 'export')
            manifest = dict(seed=42, cases_sha256='fixture')
            calls = []
            def interrupted(path, rows):
                calls.append(path)
                if len(calls) == 2:
                    raise OSError('disk full')
                return write_rows(path, rows)
            with patch('experiments.star_official.ROOT', root), patch(
                'agent_simulation.evaluation.star_requests.load_release', return_value=([c], manifest)
            ), redirect_stdout(io.StringIO()):
                with patch('agent_simulation.data.releases.write_rows', side_effect=interrupted):
                    with self.assertRaisesRegex(OSError, 'disk full') as raised:
                        export(args)
                self.assertFalse(args.output.exists())
                stages = list(root.glob('.export.pending-*'))
                self.assertEqual(len(stages), 1)
                self.assertIn(str(stages[0]), raised.exception.__notes__[0])
                export(args)
                self.assertTrue((args.output / 'manifest.json').exists())
                self.assertEqual(len((args.output / 'customer-sft.jsonl').read_text().splitlines()), 1)
                self.assertTrue(stages[0].exists())
                with self.assertRaisesRegex(ValueError, 'already exists'):
                    export(args)

    def test_default_engine_does_not_import_legacy_engine(self):
        import subprocess,sys
        result = subprocess.run([sys.executable, '-c',
            "import experiments.star_curation; import sys; "
            "assert 'agent_simulation.evaluation.star_curation' not in sys.modules; "
            ""], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
