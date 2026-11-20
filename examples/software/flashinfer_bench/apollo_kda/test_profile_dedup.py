import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ncu_mcp import Profiler


class DedupTests(unittest.TestCase):
    def test_same_candidate_cached_but_changes_and_infrastructure_retried(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "main.py").write_text("x=1")
            profiler = Profiler(
                root / "reports", [sys.executable], workspace=root, deduplicate=True
            )
            status = "execution_error"

            def launch(argv, **kwargs):
                (Path(argv[-1]) / "result.json").write_text(json.dumps({"status": status}))
                return subprocess.CompletedProcess(argv, 0)

            with patch("ncu_mcp.subprocess.run", side_effect=launch) as mocked:
                a = profiler.profile("import main", "first")
                b = profiler.profile("import main", "same computation, new wording")
                self.assertEqual(a["id"], b["id"])
                self.assertTrue(b["reused"])
                self.assertEqual(mocked.call_count, 1)
                (root / "main.py").write_text("x=2")
                self.assertNotEqual(profiler.profile("import main", "changed")["id"], a["id"])
                status = "gpu_unavailable"
                for _ in range(2):
                    profiler.profile("import main; print(main.x)", "retry infra")
                self.assertEqual(mocked.call_count, 4)


if __name__ == "__main__":
    unittest.main()
