import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import ncu_launcher
import profile_worker
from ncu_mcp import Profiler


class TransportTests(unittest.TestCase):
    def test_structured_analysis_survives_worker_queue_and_mcp(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            queue = root / "queue"
            (queue / "inbox").mkdir(parents=True)
            (queue / "outbox").mkdir()
            agent = root / "agent"
            agent.mkdir()
            ident = "b" * 32
            run = agent / ident
            run.mkdir()
            source = "import main\n"
            import hashlib

            request = {"id": ident, "sha256": hashlib.sha256(source.encode()).hexdigest()}
            (run / "request.json").write_text(json.dumps(request))
            (run / "harness.py").write_text(source)
            (queue / "inbox" / (ident + ".json")).write_text(
                json.dumps({**request, "harness_source": source})
            )
            expected = {"parser": "NVIDIA ncu_report", "key_metric_names": [], "actions": []}
            config = {"report_root": str(root / "worker"), "launcher_config": "unused"}

            def launcher(argv, **kwargs):
                folder = Path(argv[-1])
                (folder / "result.json").write_text('{"status":"complete"}')
                (folder / "summary.txt").write_text("harness log")
                (folder / "analysis.json").write_text(json.dumps(expected))
                return subprocess.CompletedProcess(argv, 0)

            with patch("profile_worker.subprocess.run", side_effect=launcher):
                profile_worker.process(queue / "inbox" / (ident + ".json"), queue, config)
            subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).with_name("queue_profile.py")),
                    "--queue",
                    str(queue),
                    str(run),
                ],
                check=True,
            )
            profiler = Profiler(agent, ["unused"])
            result = profiler.report(ident)
            self.assertEqual(result["actions"], [])
            self.assertEqual(result["parser"], expected["parser"])
            self.assertTrue(result["analysis_available"])

    def test_worker_bounds_summary_reads_and_preserves_raw_bytes(self):
        import hashlib

        class BoundedSummary:
            def __init__(self, stream):
                self.stream = stream

            def __enter__(self):
                return self

            def __exit__(self, *args):
                self.stream.close()

            def read(self, size=-1):
                if not 0 < size <= 24000:
                    raise AssertionError("unbounded summary read")
                return self.stream.read(size)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            queue = root / "queue"
            (queue / "inbox").mkdir(parents=True)
            (queue / "outbox").mkdir()
            job = queue / "inbox" / ("e" * 32 + ".json")
            job.write_text(
                json.dumps(
                    {
                        "id": job.stem,
                        "sha256": hashlib.sha256(b"pass").hexdigest(),
                        "harness_source": "pass",
                    }
                )
            )
            raw = "诊断\n".encode() + b"\xff" + b"x" * 100000
            summary = root / "reports" / job.stem / "summary.txt"

            def launcher(argv, **kwargs):
                folder = Path(argv[-1])
                (folder / "result.json").write_text('{"status":"execution_error"}')
                summary.write_bytes(raw)
                return subprocess.CompletedProcess(argv, 0)

            original_open = Path.open

            def open_file(path, *args, **kwargs):
                mode = args[0] if args else kwargs.get("mode", "r")
                if path == summary and mode == "r":
                    return BoundedSummary(original_open(path, *args, **kwargs))
                return original_open(path, *args, **kwargs)

            with (
                patch("profile_worker.subprocess.run", side_effect=launcher),
                patch.object(Path, "open", open_file),
            ):
                profile_worker.process(
                    job,
                    queue,
                    {
                        "report_root": str(root / "reports"),
                        "launcher_config": "unused",
                    },
                )
            response = json.loads((queue / "outbox" / job.name).read_text())
            self.assertEqual(response["summary"], raw.decode("utf-8", errors="replace")[:24000])
            self.assertEqual(response["result"]["status"], "execution_error")
            self.assertEqual(summary.read_bytes(), raw)

    def test_launcher_runs_operator_python_analysis(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = root / ("c" * 32)
            run.mkdir()
            (run / "request.json").write_text("{}")
            config = root / "config.json"
            config.write_text(
                json.dumps(
                    {
                        "report_root": str(root),
                        "lease_check": [sys.executable, "-c", "pass"],
                        "sandbox_argv": ["unused"],
                        "memory_bytes": 1024,
                        "timeout_seconds": 10,
                        "report_analysis_argv": [
                            sys.executable,
                            "-c",
                            "import pathlib;pathlib.Path(r'{output}').write_text('{}')",
                        ],
                    }
                )
            )

            def execute(command, log, **kwargs):
                log.write(b"profiler stdout\n")
                log.flush()
                (run / "report.ncu-rep").write_bytes(b"fixture")
                return {"status": "complete"}

            with (
                patch("ncu_launcher.run", side_effect=execute),
                patch.object(sys, "argv", ["ncu_launcher", "--config", str(config), str(run)]),
            ):
                ncu_launcher.main()
            self.assertEqual(json.loads((run / "analysis.json").read_text()), {})
            self.assertFalse((run / "report.txt").exists())


if __name__ == "__main__":
    unittest.main()
