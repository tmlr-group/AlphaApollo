"""Parser failures must not replace profiling outcomes or publish partial JSON."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import ncu_launcher
from ncu_mcp import Profiler


class AnalysisFailureTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.counter = 0

    def launch(self, analysis_argv, *, status="complete", stdout=b"profile log\n"):
        self.counter += 1
        folder = self.root / f"{self.counter:032x}"
        folder.mkdir()
        (folder / "request.json").write_text("{}")
        config = self.root / "config.json"
        config.write_text(
            json.dumps(
                {
                    "report_root": str(self.root),
                    "lease_check": [sys.executable, "-c", "pass"],
                    "sandbox_argv": ["unused"],
                    "memory_bytes": 1024,
                    "timeout_seconds": 1,
                    "report_analysis_argv": analysis_argv,
                }
            )
        )

        def execute(command, log, **kwargs):
            log.write(stdout)
            log.flush()
            (folder / "report.ncu-rep").write_bytes(b"fixture")
            return {"status": status, "exit_code": 7 if status == "execution_error" else 0}

        with (
            patch("ncu_launcher.run", side_effect=execute),
            patch.object(sys, "argv", ["ncu_launcher", "--config", str(config), str(folder)]),
        ):
            ncu_launcher.main()
        return folder, json.loads((folder / "result.json").read_text())

    def assert_unavailable(self, folder, status):
        self.assertFalse((folder / "analysis.json").exists())
        result = Profiler(self.root, ["unused"]).report(folder.name)
        self.assertEqual(result["result"]["status"], status)
        self.assertFalse(result["analysis_available"])
        self.assertTrue((folder / "report.ncu-rep").is_file())

    def test_timeout_keeps_execution_failure_and_partial_artifact(self):
        code = (
            "import pathlib,time;pathlib.Path(r'{output}').write_text('incomplete');time.sleep(30)"
        )
        folder, result = self.launch([sys.executable, "-c", code], status="execution_error")
        self.assertEqual(result["status"], "execution_error")
        self.assertEqual(result["exit_code"], 7)
        self.assertIn("TimeoutExpired", result["report_analysis_error"])
        self.assertEqual((folder / "analysis.pending.json").read_text(), "incomplete")
        self.assert_unavailable(folder, "execution_error")

    def test_missing_parser_keeps_permission_failure(self):
        folder, result = self.launch(
            [str(self.root / "missing-parser")],
            status="execution_error",
            stdout=b"ERR_NVGPUCTRPERM\n",
        )
        self.assertEqual(result["status"], "profiling_permission_denied")
        self.assertEqual(result["exit_code"], 7)
        self.assertIn("FileNotFoundError", result["report_analysis_error"])
        self.assert_unavailable(folder, "profiling_permission_denied")

    def test_failed_or_malformed_outputs_are_not_available_as_analysis(self):
        for output, exit_code in (("{}", 3), ("incomplete", 0), ("[]", 0)):
            with self.subTest(output=output, exit_code=exit_code):
                code = (
                    f"import pathlib,sys;pathlib.Path(r'{{output}}').write_text({output!r});"
                    f"sys.exit({exit_code})"
                )
                folder, result = self.launch([sys.executable, "-c", code])
                self.assertEqual(result["status"], "complete")
                self.assertIn("report_analysis_error", result)
                self.assert_unavailable(folder, "complete")
                self.assertEqual((folder / "analysis.pending.json").read_text(), output)

    def test_successful_json_object_is_published_and_pending_path_disappears(self):
        data = {"parser": "CPU fixture", "key_metric_names": [], "actions": []}
        code = f"import pathlib;pathlib.Path(r'{{output}}').write_text({json.dumps(data)!r})"
        folder, result = self.launch([sys.executable, "-c", code])
        self.assertEqual(result, {"status": "complete", "exit_code": 0})
        self.assertEqual(json.loads((folder / "analysis.json").read_text()), data)
        self.assertFalse((folder / "analysis.pending.json").exists())
        self.assertTrue(Profiler(self.root, ["unused"]).report(folder.name)["analysis_available"])


if __name__ == "__main__":
    unittest.main()
