"""Exercise the spawned inference worker using a batch-aware test double."""
import asyncio
import os
import time
import unittest

from agent_simulation.inference.local.service import LocalInferenceService


class BatchFixture:
    def __init__(self):
        self.generator_id = "fixture"

    def complete_batch(self, jobs):
        time.sleep(max(req.get("delay", 0) for _, req, _ in jobs))
        return [(call_id, len(jobs), os.getpid()) for call_id, _, _ in jobs]


class BrokenStartup:
    def __init__(self):
        raise RuntimeError('startup failure')


class SlowStartup:
    def __init__(self):
        time.sleep(30)


class ServiceTests(unittest.TestCase):
    def test_startup_timeout_reaps_worker(self):
        import multiprocessing
        before = {p.pid for p in multiprocessing.active_children()}
        with self.assertRaisesRegex(TimeoutError, 'startup.*pid=.*model=SlowStartup'):
            LocalInferenceService(SlowStartup, {}, concurrency=1, timeout=5, startup_timeout=.1)
        self.assertEqual({p.pid for p in multiprocessing.active_children()}, before)

    def test_worker_error_keeps_original_trace(self):
        with self.assertRaisesRegex(RuntimeError, 'startup failure') as raised:
            LocalInferenceService(BrokenStartup, {}, concurrency=1, timeout=5)
        self.assertIn('Inference worker startup: pid=', raised.exception.__notes__[0])
        self.assertIn('test_service.py', raised.exception.__notes__[0])

    def test_shared_worker_and_request_routing(self):
        service = LocalInferenceService(BatchFixture, {}, concurrency=2, timeout=5)
        self.addCleanup(service.close)
        async def submit():
            return await asyncio.gather(*(service.acomplete({}, call_id=str(i)) for i in range(8)))
        results = asyncio.run(submit())
        self.assertEqual([r[0] for r in results], list(map(str, range(8))))
        self.assertEqual(max(r[1] for r in results), 2)
        self.assertEqual({r[2] for r in results}, {service.process.pid})

    def test_deadline_includes_queued_requests_and_discards_late_replies(self):
        service = LocalInferenceService(BatchFixture, {}, concurrency=1, timeout=0.1)
        self.addCleanup(service.close)
        async def submit():
            return await asyncio.gather(service.acomplete({"delay": 0.3}, call_id="slow"),
                                        service.acomplete({"delay": 0.3}, call_id="queued"),
                                        return_exceptions=True)
        self.assertTrue(all(isinstance(e, TimeoutError) for e in asyncio.run(submit())))
        time.sleep(0.35)
        self.assertEqual(service.complete({}, call_id="next")[0], "next")
