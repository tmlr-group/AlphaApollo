"""Structured API replaces text paging; missing measurements remain explicit."""

import json
import tempfile
import unittest
from pathlib import Path

from ncu_mcp import Profiler


class ReportTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.profiler = Profiler(self.root, ["unused"])
        self.ident = "a" * 32
        self.run = self.root / self.ident
        self.run.mkdir()
        (self.run / "result.json").write_text('{"status":"execution_error"}')
        (self.run / "analysis.json").write_text(
            json.dumps(
                {
                    "parser": "NVIDIA ncu_report Python API",
                    "key_metric_names": ["gpu__time_duration.sum", "absent"],
                    "actions": [
                        {
                            "index": 0,
                            "name": "first",
                            "metrics": {
                                "gpu__time_duration.sum": {"value": 42, "unit": "ns"},
                                "dram__bytes_read.sum": {"value": 12},
                            },
                            "rules": [],
                        },
                        {
                            "index": 1,
                            "name": "second",
                            "metrics": {"gpu__time_duration.sum": {"value": 84, "unit": "ns"}},
                            "rules": [],
                        },
                    ],
                }
            )
        )

    def test_overview_selection_and_missing_metric(self):
        d = self.profiler.report(self.ident)
        self.assertEqual([a["name"] for a in d["actions"]], ["first", "second"])
        self.assertNotIn("next_offset", d)
        self.assertNotIn("guidance", d)
        d = self.profiler.report(self.ident, 0)
        self.assertIsNone(d["action"]["metrics"]["absent"])
        self.assertEqual(d["result"]["status"], "execution_error")
        self.assertEqual(
            list(self.profiler.report(self.ident, 0, "dram*")["action"]["metrics"]),
            ["dram__bytes_read.sum"],
        )

    def test_missing_analysis_does_not_fall_back_to_full_text(self):
        (self.run / "analysis.json").unlink()
        (self.run / "report.txt").write_text("giant text must not enter context")
        self.assertFalse(self.profiler.report(self.ident)["analysis_available"])

    def test_invalid_queries(self):
        for kwargs in [{"action": -1}, {"action": True}, {"action": 4}, {"metric": "*"}]:
            with self.assertRaises(ValueError):
                self.profiler.report(self.ident, **kwargs)
        with self.assertRaises(ValueError):
            self.profiler.report("../secret")
        with self.assertRaises(TypeError):
            self.profiler.report(self.ident, offset=0)


if __name__ == "__main__":
    unittest.main()
