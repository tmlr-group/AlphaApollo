"""A malformed stdio frame must not disable subsequent diagnostic tools."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class MCPRecoveryTests(unittest.TestCase):
    def exchange(self, lines):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = root / "config.json"
            config.write_text(
                json.dumps({"report_root": str(root / "reports"), "launcher": ["unused"]})
            )
            completed = subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).with_name("ncu_mcp.py")),
                    "--config",
                    str(config),
                ],
                input="\n".join(lines) + "\n",
                text=True,
                capture_output=True,
                timeout=5,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertEqual(completed.stderr, "")
            self.assertEqual(list((root / "reports").iterdir()), [])
            return [json.loads(line) for line in completed.stdout.splitlines()]

    def test_parse_error_then_valid_ping_in_same_process(self):
        error, success = self.exchange(
            ['{"secret":"do not echo",', '{"jsonrpc":"2.0","method":"ping","id":"next"}']
        )
        self.assertEqual(error["error"], {"code": -32700, "message": "Parse error"})
        self.assertIsNone(error["id"])
        self.assertNotIn("result", error)
        self.assertNotIn("secret", json.dumps(error))
        self.assertEqual(success, {"jsonrpc": "2.0", "id": "next", "result": {}})

    def test_invalid_request_shapes_then_tool_discovery(self):
        invalid = [
            "null",
            "42",
            '"text"',
            "[]",
            "{}",
            '{"jsonrpc":"2.0","id":1}',
            '{"jsonrpc":"2.0","id":2,"method":[]}',
            '{"jsonrpc":"1.0","id":3,"method":"ping"}',
        ]
        replies = self.exchange(invalid + ['{"jsonrpc":"2.0","method":"tools/list","id":4}'])
        self.assertEqual(len(replies), len(invalid) + 1)
        for error in replies[:-1]:
            self.assertEqual(error["error"], {"code": -32600, "message": "Invalid Request"})
            self.assertIsNone(error["id"])
            self.assertNotIn("result", error)
        self.assertEqual(replies[-1]["id"], 4)
        self.assertEqual(
            {tool["name"] for tool in replies[-1]["result"]["tools"]},
            {"ncu_profile", "ncu_report"},
        )

    def test_notifications_stay_silent_and_unknown_methods_keep_their_id(self):
        unknown, invalid_tool, ping = self.exchange(
            [
                '{"jsonrpc":"2.0","method":"notifications/initialized"}',
                '{"jsonrpc":"2.0","method":"unknown","id":"missing"}',
                json.dumps(
                    {
                        "jsonrpc": "2.0",
                        "method": "tools/call",
                        "id": 7,
                        "params": {"name": "ncu_report", "arguments": {"run_id": "bad"}},
                    }
                ),
                '{"jsonrpc":"2.0","method":"ping","id":8}',
            ]
        )
        self.assertEqual(unknown["id"], "missing")
        self.assertEqual(unknown["error"]["code"], -32601)
        self.assertTrue(invalid_tool["result"]["isError"])
        self.assertEqual(ping, {"jsonrpc": "2.0", "id": 8, "result": {}})


if __name__ == "__main__":
    unittest.main()
