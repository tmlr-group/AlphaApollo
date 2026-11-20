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
        (self.run / "result.json").write_text(json.dumps({"status": "complete"}))

    def test_full_unicode_report_reassembled_without_loss(self):
        text = "start\n" + "报告 metrics µs\n" * 6000 + "last kernel"
        (self.run / "report.txt").write_text(text)
        parts = []
        offset = 0
        while offset is not None:
            page = self.profiler.report(self.ident, offset, 7999)
            parts.append(page["summary"])
            offset = page["next_offset"]
            self.assertTrue(page["full_report_available"])
        self.assertEqual("".join(parts), text)
        self.assertEqual(self.profiler.report(self.ident, len(text) + 1)["summary"], "")

    def test_legacy_summary_honestly_marked_incomplete(self):
        (self.run / "summary.txt").write_text("old truncated summary")
        self.assertFalse(self.profiler.report(self.ident)["full_report_available"])

    def test_invalid_pages_and_traversal_rejected(self):
        for kwargs in [{"offset": -1}, {"offset": True}, {"limit": 0}, {"limit": 24001}]:
            with self.assertRaises(ValueError):
                self.profiler.report(self.ident, **kwargs)
        with self.assertRaises(ValueError):
            self.profiler.report("../secret")


if __name__ == "__main__":
    unittest.main()
