"""Reject malformed diagnostic configuration before creating run artifacts."""

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ncu_mcp import Profiler


class ProfileInputTests(unittest.TestCase):
    def test_launcher_must_be_an_argv_sequence(self):
        with tempfile.TemporaryDirectory() as tmp:
            for launcher in ("python3", b"python3", None, {"python3": True}, [], [""], [1]):
                with self.subTest(launcher=launcher):
                    root = Path(tmp) / "reports"
                    with self.assertRaisesRegex(ValueError, "launcher argv"):
                        Profiler(root, launcher)
                    self.assertFalse(root.exists())

    def test_list_and_tuple_argv_preserve_argument_boundaries(self):
        with tempfile.TemporaryDirectory() as tmp:
            for argv in (["python3", "/path with spaces/launcher.py"], ("python3", "-u")):
                with self.subTest(argv=argv):
                    profiler = Profiler(Path(tmp) / "reports", argv)
                    self.assertEqual(profiler.launcher, tuple(argv))

    def test_invalid_model_inputs_do_not_launch_or_create_attempts(self):
        with tempfile.TemporaryDirectory() as tmp:
            profiler = Profiler(tmp, ["unused"])
            invalid = (
                [{"harness_source": value} for value in (None, b"pass", "", "测" * 349526)]
                + [{"question": value} for value in (None, True, "", "q" * 4097)]
                + [{"kernel_name": value} for value in (False, 42, "", "k" * 257)]
            )
            with patch("ncu_mcp.subprocess.run") as launch:
                for override in invalid:
                    with self.subTest(field=next(iter(override))):
                        with self.assertRaises(ValueError):
                            profiler.profile(
                                **{"harness_source": "pass", "question": "why", **override}
                            )
                        self.assertEqual(list(Path(tmp).iterdir()), [])
                launch.assert_not_called()

    def test_exact_utf8_budget_preserves_source_and_max_length_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            launcher = root / "launcher.py"
            launcher.write_text(
                "import pathlib, sys\n"
                "output = pathlib.Path(sys.argv[1]) / 'result.json'\n"
                'output.write_text(\'{"status":"complete"}\')\n'
            )
            profiler = Profiler(root / "reports", [sys.executable, str(launcher)])
            # Exactly 1 MiB of bytes, with fewer Unicode code points.
            source = "é" * (512 * 1024)
            answer = profiler.profile(source, "问" * 4096, "k" * 256)
            run = profiler.root / answer["id"]
            self.assertEqual((run / "harness.py").read_bytes(), source.encode())
            request = json.loads((run / "request.json").read_text())
            self.assertEqual(request["sha256"], hashlib.sha256(source.encode()).hexdigest())
            self.assertEqual(request["question"], "问" * 4096)
            self.assertEqual(request["kernel_name"], "k" * 256)
            self.assertEqual(answer["result"], {"status": "complete"})


if __name__ == "__main__":
    unittest.main()
