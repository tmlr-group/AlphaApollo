import json
import os
import tempfile
import unittest
from pathlib import Path

from queue_state import atomic, digest
from route_queue import route_once


class RouterTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.ingress = root / "ingress"
        self.ingress.mkdir()
        self.outbox = root / "outbox"
        self.outbox.mkdir()
        self.workers = [root / "first", root / "second"]
        for worker in self.workers:
            (worker / "inbox").mkdir(parents=True)
        self.jobs = []
        for index in range(4):
            payload = {"task": index}
            name = digest(payload) + ".json"
            atomic(self.ingress / name, payload)
            self.jobs.append(name)

    def route(self):
        return route_once(self.ingress, self.workers, self.outbox)

    def test_two_workers_claim_distinct_jobs_and_restart_does_not_duplicate(self):
        assignments = self.route()
        self.assertEqual(len(assignments), 2)
        self.assertEqual(len({a["job"] for a in assignments}), 2)
        self.assertEqual(self.route(), [])
        self.assertEqual(len(list(self.ingress.glob("*.json"))), 4)

    def test_keep_active_worker_untouched_and_use_other(self):
        name = self.jobs[0]
        atomic(self.workers[0] / "inbox" / name, json.loads((self.ingress / name).read_text()))
        assignments = self.route()
        self.assertEqual(len(assignments), 1)
        self.assertEqual(assignments[0]["worker"], str(self.workers[1]))
        self.assertEqual(self.route(), [])

    def test_completion_reuses_worker_without_replaying_finished_job(self):
        first = self.route()
        atomic(self.outbox / (first[0]["job"] + ".json"), {"status": "complete"})
        next_jobs = self.route()
        self.assertEqual(len(next_jobs), 1)
        self.assertEqual(next_jobs[0]["worker"], first[0]["worker"])
        self.assertNotIn(next_jobs[0]["job"], {j["job"] for j in first})

    def test_duplicate_claim_is_an_error_not_a_second_execution(self):
        name = self.jobs[0]
        for worker in self.workers:
            atomic(worker / "inbox" / name, json.loads((self.ingress / name).read_text()))
        with self.assertRaisesRegex(RuntimeError, "Duplicate"):
            self.route()

    def test_corrupt_request_is_rejected(self):
        (self.ingress / self.jobs[0]).write_text("{}")
        os.utime(self.ingress / self.jobs[0], ns=(0, 0))
        with self.assertRaisesRegex(RuntimeError, "Corrupt"):
            self.route()

    def test_same_definition_waits_for_active_cache_preparation(self):
        active = {"task_id": "prefill", "round": 1}
        waiting = {"task_id": "prefill", "round": 2}
        atomic(self.workers[0] / "inbox" / (digest(active) + ".json"), active)
        path = self.ingress / (digest(waiting) + ".json")
        atomic(path, waiting)
        os.utime(path, ns=(0, 0))
        assigned = self.route()
        self.assertEqual(len(assigned), 1)
        self.assertNotEqual(assigned[0]["job"], digest(waiting))
