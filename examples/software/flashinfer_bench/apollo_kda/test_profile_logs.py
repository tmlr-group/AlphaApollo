"""Bounded log reads retain the previous summary and permission-failure semantics."""

import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ncu_launcher import log_summary


class LogSummaryTests(unittest.TestCase):
    def check_log(self, raw):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ncu.log"
            path.write_bytes(raw)
            # Match the original full-text behavior, including newline normalization.
            original = path.read_text(errors="replace")
            expected = (original[-24000:], "ERR_NVGPUCTRPERM" in original)
            self.assertEqual(log_summary(path), expected)
            self.assertEqual(path.read_bytes(), raw)

    def test_empty_and_short_logs(self):
        for raw in (b"", b"profiler stdout\n", b"a\r\nb\rc\n", b"ERR_NVGPUCTRPERM"):
            with self.subTest(raw=raw):
                self.check_log(raw)

    def test_permission_marker_spans_chunks_and_falls_outside_summary(self):
        self.check_log(b"x" * (64 * 1024 - 8) + b"ERR_NVGPUCTRPERM" + b"y" * 100000 + b"tail\n")

    def test_unicode_and_invalid_utf8_preserve_character_tail(self):
        self.check_log(("kernel 测试\r\n" * 17000).encode() + b"\xff\xfe" + "结尾\n".encode())

    def test_similar_but_separate_text_is_not_a_permission_error(self):
        self.check_log(b"ERR_NVGPUCTRPE" + b"x" * 100000 + b"RM")

    def test_reader_never_requests_the_whole_log(self):
        class BoundedReader(io.StringIO):
            def read(self, size=-1):
                if not 0 < size <= 64 * 1024:
                    raise AssertionError("unbounded log read")
                return super().read(size)

        text = "long diagnostic line " * 100000
        with patch.object(Path, "open", return_value=BoundedReader(text)):
            self.assertEqual(log_summary(Path("fixture.log")), (text[-24000:], False))


if __name__ == "__main__":
    unittest.main()
