"""Invalid wait bounds must fail before publishing diagnostic work."""

import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class QueueWaitTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.queue = self.root / "queue"
        (self.queue / "inbox").mkdir(parents=True)
        (self.queue / "outbox").mkdir()
        self.run = self.root / "run"
        self.run.mkdir()
        self.ident = "d" * 32
        source = "pass\n"
        request = {
            "id": self.ident,
            "sha256": hashlib.sha256(source.encode()).hexdigest(),
        }
        (self.run / "request.json").write_text(json.dumps(request))
        (self.run / "harness.py").write_text(source)
        # A ready response makes even the old infinite-wait path finish locally.
        self.response = self.queue / "outbox" / (self.ident + ".json")
        self.response.write_text(
            json.dumps({**request, "result": {"status": "complete"}, "summary": "done"})
        )

    def invoke(self, wait):
        return subprocess.run(
            [
                sys.executable,
                str(Path(__file__).with_name("queue_profile.py")),
                "--queue",
                str(self.queue),
                "--wait-seconds=" + wait,
                str(self.run),
            ],
            text=True,
            capture_output=True,
            timeout=5,
        )

    def test_nonfinite_and_nonpositive_waits_publish_nothing(self):
        for wait in ("nan", "inf", "-inf", "1e309", "0", "-1"):
            with self.subTest(wait=wait):
                result = self.invoke(wait)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("finite positive", result.stderr)
                self.assertEqual(list((self.queue / "inbox").iterdir()), [])
                self.assertFalse((self.run / "result.json").exists())

    def test_finite_wait_preserves_response_identity_and_status(self):
        result = self.invoke("0.1")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads((self.run / "result.json").read_text()), {"status": "complete"})
        self.assertEqual((self.run / "summary.txt").read_text(), "done")
        request = json.loads((self.queue / "inbox" / (self.ident + ".json")).read_text())
        self.assertEqual(request["id"], self.ident)
        self.assertEqual(request["harness_source"], "pass\n")

    def test_finite_wait_without_worker_remains_an_explicit_timeout(self):
        self.response.unlink()
        result = self.invoke("0.001")
        self.assertEqual(result.returncode, 0, result.stderr)
        record = json.loads((self.run / "result.json").read_text())
        self.assertEqual(record["status"], "profiling_queue_timeout")
        self.assertIn("not a score", record["reason"])


if __name__ == "__main__":
    unittest.main()
