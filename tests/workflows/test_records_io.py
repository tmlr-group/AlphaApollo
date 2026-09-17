from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from alphaapollo.workflows.records import _file_sha256, _write_json


def test_record_bytes_and_digest_remain_compatible(tmp_path: Path) -> None:
    path = tmp_path / "record.json"
    payload = {"text": "robot \u673a\u5668\u4eba" * 200000, "values": [0, 1, None, True]}
    expected = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False).encode("utf-8")
    _write_json(path, payload)
    assert path.read_bytes() == expected
    assert _file_sha256(path) == hashlib.sha256(expected).hexdigest()
    assert list(tmp_path.iterdir()) == [path]


def test_failed_record_write_preserves_previous_file(tmp_path: Path) -> None:
    path = tmp_path / "record.json"
    path.write_text("previous", encoding="utf-8")
    with pytest.raises(ValueError):
        _write_json(path, {"written_first": [1, 2], "invalid": float("nan")})
    assert path.read_text(encoding="utf-8") == "previous"
    assert list(tmp_path.iterdir()) == [path]
