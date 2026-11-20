"""Exercise multi-launch export and old-NCU capability errors without a GPU."""

import json
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from ncu_analysis import export


class ExportTests(unittest.TestCase):
    def test_all_ranges_and_actions_are_archived_and_missing_rules_explicit(self):
        class Action:
            def name(self):
                return "test_kernel"

        class Range:
            def num_actions(self):
                return 2

            def action_by_idx(self, index):
                return Action()

        class Report:
            def num_ranges(self):
                return 2

            def range_by_idx(self, index):
                return Range()

        def dump(action, path):
            path.write_text(
                json.dumps([{"name": "gpu__time_duration.sum", "value": 123, "unit": "s"}])
            )

        api = types.SimpleNamespace(load_report=lambda p: Report())
        helper = types.SimpleNamespace(
            dump_all_metrics=dump, B200_KEY_METRICS=["gpu__time_duration.sum"]
        )
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict("sys.modules", {"ncu_report": api, "ncu_utils": helper}),
        ):
            root = Path(tmp)
            data = export(root / "input.ncu-rep", root / "analysis.json", root, root)
            self.assertEqual(len(data["actions"]), 4)
            self.assertEqual(len(list((root / "analysis").glob("*.json"))), 4)
            self.assertEqual(
                [(a["range"], a["action"]) for a in data["actions"]],
                [(0, 0), (0, 1), (1, 0), (1, 1)],
            )
            self.assertIsNone(data["actions"][0]["rules"])
            self.assertIn("rule_results_as_dicts", data["actions"][0]["rule_error"])
            self.assertEqual(data["actions"][0]["metrics"]["gpu__time_duration.sum"]["value"], 123)


if __name__ == "__main__":
    unittest.main()
