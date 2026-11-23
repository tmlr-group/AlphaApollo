import json
import tempfile
import unittest
from pathlib import Path

import coordination


class CoordinationTests(unittest.TestCase):
    def test_group_membership_and_duplicate_rejection(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "group.json"
            config = {"directory": d, "members": [{"queue": d + "/q", "reason": "experiment"}]}
            p.write_text(json.dumps(config))
            self.assertEqual(coordination.load(p, d + "/q", "experiment"), config)
            with self.assertRaises(ValueError):
                coordination.load(p, d + "/other", "experiment")
            config["members"] *= 2
            p.write_text(json.dumps(config))
            with self.assertRaises(ValueError):
                coordination.load(p, d + "/q", "experiment")
            self.assertIsNone(coordination.load(None, d, "any"))

    def test_allocation_lock_is_exclusive_and_released(self):
        with tempfile.TemporaryDirectory() as d:
            c = {"directory": d}
            with coordination.guard(c, "allocation.lock") as first:
                self.assertTrue(first)
                with coordination.guard(c, "allocation.lock") as second:
                    self.assertFalse(second)
            with coordination.guard(c, "allocation.lock") as third:
                self.assertTrue(third)

    def test_only_explicit_group_holds_are_shared(self):
        from unittest.mock import patch

        import qpool_worker as worker

        group = {"members": [{"reason": "one"}, {"reason": "two"}]}
        h = {"gpus": [{"hold": {"user": worker.USER, "reason": r}} for r in ["two", "unrelated"]]}
        with patch.object(worker, "COORD", group):
            self.assertEqual(worker.owned_holds(h), h["gpus"][:1])
            h["gpus"][0]["hold"]["user"] = "someone-else"
            self.assertEqual(worker.owned_holds(h), [])

    def test_gpu_locks_allow_distinct_cards_and_release_on_error(self):
        with tempfile.TemporaryDirectory() as d:
            c = {"directory": d}
            with self.assertRaises(RuntimeError):
                with coordination.guard(c, "gpu-first.lock") as first:
                    self.assertTrue(first)
                    with coordination.guard(c, "gpu-second.lock") as other:
                        self.assertTrue(other)
                    with coordination.guard(c, "gpu-first.lock") as duplicate:
                        self.assertFalse(duplicate)
                    raise RuntimeError("scorer failure")
            with coordination.guard(c, "gpu-first.lock") as after:
                self.assertTrue(after)

    def test_priority_reserves_card_only_for_waiting_peer(self):
        import os

        from gpu_ownership import identity

        with tempfile.TemporaryDirectory() as d:
            high = Path(d) / "high"
            low = Path(d) / "low"
            (high / "inbox").mkdir(parents=True)
            (high / "outbox").mkdir()
            (high / "inbox/job.json").write_text("{}")
            config = {
                "members": [
                    {"queue": str(high), "priority": 10},
                    {"queue": str(low), "priority": 0},
                ]
            }
            self.assertEqual(coordination.waiting_higher_priority(config, low), 1)
            self.assertEqual(coordination.select_available([{"index": 1}], 1), [])
            self.assertEqual(
                coordination.select_available([{"index": 1}, {"index": 0}], 1), [{"index": 1}]
            )
            # A confirmed live peer is already served and does not reserve an extra GPU.
            (high / "state.json").write_text(
                json.dumps({"active": {"process": identity(os.getpid())}})
            )
            if identity(os.getpid()) is not None:
                self.assertEqual(coordination.waiting_higher_priority(config, low), 0)
            self.assertEqual(coordination.waiting_higher_priority(config, high), 0)

    def test_only_failed_group_requests_back_off(self):
        from unittest.mock import patch

        import qpool_worker as w

        with patch.object(w, "COORD", {"members": []}):
            self.assertEqual(
                w.acquisition_decision(
                    [1], {"gpus": []}, {"gpus": []}, {"last_request": 999}, 1000
                ),
                "request",
            )
            self.assertEqual(
                w.acquisition_decision(
                    [1], {"gpus": []}, {"gpus": []}, {"last_request_failure": 999}, 1000
                ),
                "backoff",
            )
            self.assertEqual(
                w.acquisition_decision(
                    [1], {"gpus": []}, {"gpus": []}, {"request_pending": {"time": 999}}, 1000
                ),
                "reconcile_request",
            )
