"""Invalid wait bounds must fail before publishing diagnostic work."""

import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import queue_profile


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

    def test_same_request_retry_preserves_published_bytes(self):
        request = json.loads((self.run / "request.json").read_text())
        original = json.dumps({**request, "harness_source": "pass\n"}, indent=4).encode()
        job = self.queue / "inbox" / (self.ident + ".json")
        job.write_bytes(original)
        completed = self.invoke("0.1")
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(job.read_bytes(), original)
        self.assertEqual(list((self.queue / "inbox").iterdir()), [job])

    def test_conflicting_request_does_not_replace_existing_job(self):
        job = self.queue / "inbox" / (self.ident + ".json")
        original = b'{"id":"existing evidence must survive"}'
        job.write_bytes(original)
        completed = self.invoke("0.1")
        self.assertNotEqual(completed.returncode, 0)
        self.assertIn("Conflicting profiling request", completed.stderr)
        self.assertEqual(job.read_bytes(), original)
        self.assertEqual(list((self.queue / "inbox").iterdir()), [job])
        self.assertFalse((self.run / "result.json").exists())

    def test_malformed_response_does_not_publish_partial_artifacts(self):
        envelope = json.loads(self.response.read_text())
        invalid = (
            [None, []]
            + [
                {**envelope, "result": value}
                for value in (None, [], "complete", {}, {"status": ""}, {"status": True})
            ]
            + [{**envelope, "summary": 4}, {**envelope, "analysis": []}]
        )
        for data in invalid:
            with self.subTest(data=data):
                self.response.write_text(json.dumps(data))
                result = self.invoke("0.1")
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("Invalid profiling response", result.stderr)
                for name in ("result.json", "summary.txt", "analysis.json"):
                    self.assertFalse((self.run / name).exists(), name)

    def test_valid_failure_response_preserves_details_and_analysis(self):
        envelope = json.loads(self.response.read_text())
        result = {"status": "execution_error", "exit_code": 7, "custom_detail": {"phase": "run"}}
        analysis = {"parser": "fixture", "actions": [], "key_metric_names": []}
        self.response.write_text(json.dumps({**envelope, "result": result, "analysis": analysis}))
        completed = self.invoke("0.1")
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(json.loads((self.run / "result.json").read_text()), result)
        self.assertEqual(json.loads((self.run / "analysis.json").read_text()), analysis)

    def test_response_identity_mismatch_preserves_evidence_without_importing_it(self):
        envelope = json.loads(self.response.read_text())
        for changed in ({"id": "a" * 32}, {"sha256": "0" * 64}):
            with self.subTest(changed=changed):
                raw = json.dumps({**envelope, **changed}, indent=2).encode()
                self.response.write_bytes(raw)
                completed = self.invoke("0.1")
                self.assertNotEqual(completed.returncode, 0)
                self.assertIn("response identity mismatch", completed.stderr)
                self.assertEqual(self.response.read_bytes(), raw)
                for name in ("result.json", "summary.txt", "analysis.json"):
                    self.assertFalse((self.run / name).exists())

    def test_late_worker_response_does_not_rewrite_retained_client_timeout(self):
        import profile_worker

        self.response.unlink()
        completed = self.invoke("0.001")
        self.assertEqual(completed.returncode, 0, completed.stderr)
        retained = (self.run / "result.json").read_bytes()
        self.assertEqual(json.loads(retained)["status"], "profiling_queue_timeout")
        evidence = self.root / "late-preflight.txt"
        evidence.write_text("CPU-only late-response fixture")
        profile_worker.process(
            self.queue / "inbox" / (self.ident + ".json"),
            self.queue,
            {
                "report_root": str(self.root / "worker"),
                "unavailable_evidence": str(evidence),
                "unavailable_reason": "CPU-only fixture",
            },
        )
        self.assertEqual(
            json.loads(self.response.read_text())["result"]["status"], "profiling_unavailable"
        )
        self.assertEqual((self.run / "result.json").read_bytes(), retained)
        self.assertFalse((self.run / "analysis.json").exists())

    def test_finite_wait_without_worker_remains_an_explicit_timeout(self):
        self.response.unlink()
        result = self.invoke("0.001")
        self.assertEqual(result.returncode, 0, result.stderr)
        record = json.loads((self.run / "result.json").read_text())
        self.assertEqual(record["status"], "profiling_queue_timeout")
        self.assertIn("not a score", record["reason"])

    def test_poll_sleep_respects_remaining_fractional_deadline(self):
        self.response.unlink()
        clock = [0.0]
        sleeps = []

        def sleep(seconds):
            sleeps.append(seconds)
            clock[0] += seconds

        argv = ["queue_profile", "--queue", str(self.queue), "--wait-seconds=1.25", str(self.run)]
        with (
            patch.object(sys, "argv", argv),
            patch.object(queue_profile.time, "monotonic", side_effect=lambda: clock[0]),
            patch.object(queue_profile.time, "sleep", side_effect=sleep),
        ):
            queue_profile.main()
        self.assertEqual(sleeps, [1.0, 0.25])
        self.assertEqual(clock[0], 1.25)
        self.assertEqual(
            json.loads((self.run / "result.json").read_text())["status"], "profiling_queue_timeout"
        )

    def test_crlf_harness_reaches_worker_with_original_identity(self):
        import profile_worker

        raw = "# 测试\r\npass\r\n".encode()
        (self.run / "harness.py").write_bytes(raw)
        request = {"id": self.ident, "sha256": hashlib.sha256(raw).hexdigest()}
        (self.run / "request.json").write_text(json.dumps(request))
        self.response.write_text(json.dumps({**request, "result": {"status": "complete"}}))
        result = self.invoke("0.1")
        self.assertEqual(result.returncode, 0, result.stderr)
        job = self.queue / "inbox" / (self.ident + ".json")
        evidence = self.root / "preflight.txt"
        evidence.write_text("CPU-only fixture; no GPU profiling")
        profile_worker.process(
            job,
            self.queue,
            {
                "report_root": str(self.root / "worker"),
                "unavailable_evidence": str(evidence),
                "unavailable_reason": "CPU-only fixture",
            },
        )
        self.assertEqual(json.loads(job.read_text())["harness_source"].encode(), raw)
        self.assertEqual((self.root / "worker" / self.ident / "harness.py").read_bytes(), raw)
        self.assertEqual(
            json.loads(self.response.read_text())["result"]["status"], "profiling_unavailable"
        )

    def test_changed_harness_is_rejected_before_queue_publication(self):
        (self.run / "harness.py").write_text("raise RuntimeError('changed after freezing')\n")
        result = self.invoke("0.1")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("source identity mismatch", result.stderr)
        self.assertEqual(list((self.queue / "inbox").iterdir()), [])
        self.assertFalse((self.run / "result.json").exists())

    def test_oversized_harness_is_rejected_before_queue_publication(self):
        (self.run / "harness.py").write_bytes(b"x" * (1024 * 1024 + 1))
        result = self.invoke("0.1")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Oversized profiling harness", result.stderr)
        self.assertEqual(list((self.queue / "inbox").iterdir()), [])
        self.assertFalse((self.run / "result.json").exists())


if __name__ == "__main__":
    unittest.main()
