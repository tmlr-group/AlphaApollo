import json
import tempfile
import unittest
from pathlib import Path

from recovery import prepare_retry


class RecoveryTests(unittest.TestCase):
    def test_preserve_failed_attempt_and_never_retry_completed(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "rounds/round-01"
            f.mkdir(parents=True)
            (f / "generation-exit.json").write_text('{"code": 1}')
            (f / "generation.log").write_text("502 gateway failure")
            a = prepare_retry(d, 1, "generation", "verified gateway 502")
            self.assertEqual((a / "generation.log").read_text(), "502 gateway failure")
            self.assertEqual(json.loads((f / "retry.json").read_text())["generation"], 1)
            (f / "result.json").write_text("{}")
            with self.assertRaises(ValueError):
                prepare_retry(d, 1, "generation", "retry")

    def test_uncertain_inflight_call_cannot_retry(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "rounds/round-01").mkdir(parents=True)
            with self.assertRaises(FileNotFoundError):
                prepare_retry(d, 1, "generation", "unknown")
