"""Reject malformed diagnostic configuration before creating run artifacts."""

import tempfile
import unittest
from pathlib import Path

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


if __name__ == "__main__":
    unittest.main()
