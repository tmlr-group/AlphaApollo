import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from candidate_snapshot import package
from ncu_mcp import Profiler


class SnapshotTests(unittest.TestCase):
    def test_frozen_candidate_import_and_real_source_in_separate_cwd(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "main.py").write_text("def answer():\n    return 42\n")
            harness = (
                "from __future__ import annotations\nimport main, inspect\n"
                "assert main.answer() == 42\n"
                "assert 'return 42' in inspect.getsource(main.answer)\nprint('PASS')"
            )
            source, sha = package(harness, root)
            (root / "main.py").write_text("raise RuntimeError('mutated')")
            (root / "harness.py").write_text(source)
            result = subprocess.run(
                [sys.executable, str(root / "harness.py")],
                cwd="/",
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertEqual(result.stdout.strip(), "PASS")
            self.assertEqual(len(sha), 64)

    def test_symlink_missing_and_oversized_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(FileNotFoundError):
                package("pass", root)
            (root / "secret").write_text("private")
            (root / "main.py").symlink_to(root / "secret")
            with self.assertRaises(OSError):
                package("pass", root)
            (root / "main.py").unlink()
            (root / "main.py").write_text("x" * (1024 * 1024 + 1))
            with self.assertRaises(ValueError):
                package("pass", root)

    def test_profiler_records_candidate_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "main.py").write_text("VALUE = 7")
            profiler = Profiler(root / "reports", [sys.executable], workspace=root)

            def launch(argv, **kwargs):
                run = Path(argv[-1])
                (run / "result.json").write_text('{"status":"complete"}')
                self.assertIn("candidate_sha256", json.loads((run / "request.json").read_text()))
                return subprocess.CompletedProcess(argv, 0)

            with patch("ncu_mcp.subprocess.run", side_effect=launch):
                self.assertEqual(
                    profiler.profile("import main", "check")["result"]["status"], "complete"
                )


if __name__ == "__main__":
    unittest.main()
