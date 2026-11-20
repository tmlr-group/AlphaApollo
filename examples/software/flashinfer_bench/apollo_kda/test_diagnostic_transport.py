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
