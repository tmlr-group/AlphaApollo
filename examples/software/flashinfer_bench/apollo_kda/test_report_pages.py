"""Structured API replaces text paging; missing measurements remain explicit."""

import json
import subprocess
import sys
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

    def test_direct_launcher_summary_is_bounded_without_losing_report_data(self):
        summary = self.run / "summary.txt"
        for raw in (("诊断\n" * 10000).encode(), b"log\xff\n" + b"x" * 30000):
            with self.subTest(invalid_utf8=b"\xff" in raw):
                summary.write_bytes(raw)
                answer = self.profiler.report(self.ident, action=0)
                self.assertEqual(
                    answer["harness_log"], raw.decode("utf-8", errors="replace")[:24000]
                )
                self.assertEqual(answer["result"]["status"], "execution_error")
                self.assertEqual(answer["action"]["metrics"]["gpu__time_duration.sum"]["value"], 42)
                self.assertEqual(summary.read_bytes(), raw)

    def test_invalid_queries(self):
        for kwargs in [{"action": -1}, {"action": True}, {"action": 4}, {"metric": "*"}]:
            with self.assertRaises(ValueError):
                self.profiler.report(self.ident, **kwargs)
        with self.assertRaises(ValueError):
            self.profiler.report("../secret")
        with self.assertRaises(TypeError):
            self.profiler.report(self.ident, offset=0)

    def test_invalid_run_ids_fail_before_artifact_lookup(self):
        for identifier in (None, 1, True, [], ["a"] * 32, b"a" * 32, "A" * 32, "a" * 31):
            with self.subTest(identifier=identifier):
                with self.assertRaisesRegex(ValueError, "Invalid run id"):
                    self.profiler.report(identifier)

    def test_metric_requires_action_even_when_report_artifacts_are_missing(self):
        for missing in (None, "analysis.json", "result.json"):
            if missing is not None:
                (self.run / missing).unlink()
            with self.subTest(missing=missing):
                with self.assertRaisesRegex(ValueError, "metric requires action"):
                    self.profiler.report(self.ident, metric="dram*")

    def mcp_requests(self, requests):
        config = self.root / "config.json"
        config.write_text(json.dumps({"report_root": str(self.root), "launcher": ["unused"]}))
        completed = subprocess.run(
            [sys.executable, str(Path(__file__).with_name("ncu_mcp.py")), "--config", str(config)],
            input="".join(
                json.dumps({"jsonrpc": "2.0", "id": i, **request}) + "\n"
                for i, request in enumerate(requests)
            ),
            text=True,
            capture_output=True,
            timeout=10,
            check=True,
        )
        replies = [json.loads(line) for line in completed.stdout.splitlines()]
        self.assertEqual([reply["id"] for reply in replies], list(range(len(requests))))
        return [reply["result"] for reply in replies]

    def test_mcp_report_contract_and_recovery(self):
        arguments = [
            {"run_id": self.ident, "metric": "dram*"},
            {"run_id": self.ident},
            {"run_id": self.ident, "action": 0},
            {"run_id": self.ident, "action": 0, "metric": "dram*"},
            {"run_id": self.ident, "action": 1, "metric": "gpu__time_duration.sum"},
        ]
        catalog, error, *answers = self.mcp_requests(
            [{"method": "tools/list"}]
            + [
                {"method": "tools/call", "params": {"name": "ncu_report", "arguments": args}}
                for args in arguments
            ]
        )
        tool = next(tool for tool in catalog["tools"] if tool["name"] == "ncu_report")
        self.assertIn("metric requires action", tool["description"])
        schema = tool["inputSchema"]
        self.assertEqual(schema["required"], ["run_id"])
        self.assertEqual(schema["properties"]["action"]["minimum"], 0)
        self.assertIn("requires action", schema["properties"]["metric"]["description"])
        self.assertEqual(schema["properties"]["metric"]["minLength"], 1)
        self.assertEqual(schema["properties"]["metric"]["maxLength"], 256)
        self.assertTrue(error["isError"])
        message = error["content"][0]["text"]
        self.assertIn("metric requires action", message)
        self.assertIn("run_id only", message)
        self.assertIn("zero-based", message)
        for answer in answers:
            self.assertFalse(answer["isError"])
        overview, selected, glob, exact = [
            json.loads(answer["content"][0]["text"]) for answer in answers
        ]
        self.assertEqual([action["index"] for action in overview["actions"]], [0, 1])
        self.assertEqual(selected["action"]["index"], 0)
        self.assertIsNone(selected["action"]["metrics"]["absent"])
        self.assertEqual(selected["result"]["status"], "execution_error")
        self.assertEqual(glob["action"]["metrics"], {"dram__bytes_read.sum": {"value": 12}})
        self.assertEqual(
            exact["action"]["metrics"], {"gpu__time_duration.sum": {"value": 84, "unit": "ns"}}
        )

    def test_discovery_advertises_runtime_input_bounds(self):
        catalog = self.mcp_requests([{"method": "tools/list"}])[0]
        schemas = {tool["name"]: tool["inputSchema"]["properties"] for tool in catalog["tools"]}
        profile = schemas["ncu_profile"]
        for name, limit in (("question", 4096), ("kernel_name", 256)):
            self.assertEqual(profile[name]["minLength"], 1)
            self.assertEqual(profile[name]["maxLength"], limit)
        self.assertEqual(profile["harness_source"]["minLength"], 1)
        self.assertIn("UTF-8 bytes", profile["harness_source"]["description"])
        # JSON Schema string length is not a UTF-8 byte budget.
        self.assertNotIn("maxLength", profile["harness_source"])
        identifier = schemas["ncu_report"]["run_id"]
        self.assertEqual((identifier["minLength"], identifier["maxLength"]), (32, 32))
        self.assertEqual(identifier["pattern"], "^[0-9a-f]{32}$")

    def test_mcp_rejects_metric_without_action_when_analysis_is_missing(self):
        (self.run / "analysis.json").unlink()
        error, overview = self.mcp_requests(
            [
                {"method": "tools/call", "params": {"name": "ncu_report", "arguments": args}}
                for args in ({"run_id": self.ident, "metric": "*"}, {"run_id": self.ident})
            ]
        )
        self.assertTrue(error["isError"])
        self.assertIn("metric requires action", error["content"][0]["text"])
        self.assertFalse(overview["isError"])
        answer = json.loads(overview["content"][0]["text"])
        self.assertFalse(answer["analysis_available"])
        self.assertEqual(answer["result"]["status"], "execution_error")


if __name__ == "__main__":
    unittest.main()
