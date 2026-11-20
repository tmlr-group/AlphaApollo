"""Repeated requests are not blocked or replaced by cached observations."""

import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ncu_mcp import Profiler


class RepeatTests(unittest.TestCase):
    def test_identical_requests_execute_independently(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Profiler(tmp, ["unused"])

            def launch(argv, **kwargs):
                (Path(argv[-1]) / "result.json").write_text('{"status":"complete"}')
                return subprocess.CompletedProcess(argv, 0)

            with patch("ncu_mcp.subprocess.run", side_effect=launch) as run:
                a = p.profile("pass", "question")
                b = p.profile("pass", "question")
            self.assertEqual(run.call_count, 2)
            self.assertNotEqual(a["id"], b["id"])
            self.assertNotIn("reused", b)


if __name__ == "__main__":
    unittest.main()
