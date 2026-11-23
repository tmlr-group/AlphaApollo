"""A diagnostic STOP applies before the next job, without interrupting a job."""

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import profile_worker


class WorkerStopTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.queue = self.root / "queue"
        (self.queue / "inbox").mkdir(parents=True)
        (self.queue / "outbox").mkdir()
        evidence = self.root / "preflight.txt"
        evidence.write_text("CPU-only fixture; no GPU profiling")
        self.config = self.root / "config.json"
        self.config.write_text(
            json.dumps(
                {
                    "queue": str(self.queue),
                    "report_root": str(self.root / "reports"),
                    "unavailable_evidence": str(evidence),
                    "unavailable_reason": "CPU-only fixture",
                }
            )
        )
        self.jobs = []
        for prefix in ("a", "b"):
            identifier = prefix * 32
            job = self.queue / "inbox" / (identifier + ".json")
            job.write_text(
                json.dumps(
                    {
                        "id": identifier,
                        "harness_source": "pass\n",
                        "sha256": hashlib.sha256(b"pass\n").hexdigest(),
                    }
                )
            )
            self.jobs.append(job)

    def test_stop_during_first_job_leaves_next_job_queued(self):
        process = profile_worker.process

        def finish_and_stop(*args):
            process(*args)
            (self.queue / "STOP").touch()

        with (
            patch.object(sys, "argv", ["profile_worker", str(self.config)]),
            patch.object(profile_worker, "process", side_effect=finish_and_stop) as calls,
            patch.object(profile_worker.time, "sleep") as sleep,
        ):
            profile_worker.main()
        self.assertEqual(calls.call_count, 1)
        sleep.assert_not_called()
        first = self.queue / "outbox" / self.jobs[0].name
        self.assertEqual(json.loads(first.read_text())["result"]["status"], "profiling_unavailable")
        self.assertFalse((self.queue / "outbox" / self.jobs[1].name).exists())
        self.assertTrue(self.jobs[1].exists())

    def test_existing_stop_starts_no_job(self):
        (self.queue / "STOP").touch()
        with (
            patch.object(sys, "argv", ["profile_worker", str(self.config)]),
            patch.object(profile_worker, "process") as process,
            patch.object(profile_worker.time, "sleep") as sleep,
        ):
            profile_worker.main()
        process.assert_not_called()
        sleep.assert_not_called()
        self.assertEqual(list((self.queue / "outbox").iterdir()), [])


if __name__ == "__main__":
    unittest.main()
