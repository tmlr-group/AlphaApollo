"""Workflow record publication preserves committed bytes and owns its temporary files."""

from pathlib import Path

import pytest

from alphaapollo.records.workflow import storage
from alphaapollo.workflows._data import projection


@pytest.fixture(params=["result-json", "compact-json", "event-jsonl"])
def record_writer(request):
    payload = {"z": 1, "label": "µ"}
    if request.param != "event-jsonl":
        indent = None if request.param == "compact-json" else 2

        def write(path):
            storage._write_json(path, payload, indent=indent)

        expected = '{"z":1,"label":"µ"}' if indent is None else '{\n  "z": 1,\n  "label": "µ"\n}'
    else:

        def write(path):
            projection._write_trajectory_events([payload], path)

        expected = '{"label": "µ", "z": 1}\n'
    return write, expected.encode("utf-8")


def test_record_publication_preserves_existing_wire_bytes(tmp_path, record_writer):
    write, expected = record_writer
    path = tmp_path / "record.json"
    write(path)
    assert path.read_bytes() == expected
    assert set(tmp_path.iterdir()) == {path}


@pytest.mark.parametrize("failure", ["partial-write", "replace"])
def test_failed_record_publication_cleans_up_and_can_retry(
    tmp_path, monkeypatch, record_writer, failure
):
    write, expected = record_writer
    path = tmp_path / "record.json"
    committed = b'{"committed": true}\n'
    path.write_bytes(committed)
    original_write = Path.write_text

    def fail_write(temporary, text, *args, **kwargs):
        original_write(temporary, text[:5], *args, **kwargs)
        raise OSError("injected partial write")

    def fail_replace(*args, **kwargs):
        raise OSError("injected publication failure")

    with monkeypatch.context() as scoped:
        if failure == "partial-write":
            scoped.setattr(Path, "write_text", fail_write)
        else:
            scoped.setattr(storage.os, "replace", fail_replace)
        with pytest.raises(OSError, match="injected"):
            write(path)

    assert path.read_bytes() == committed
    assert set(tmp_path.iterdir()) == {path}
    write(path)
    assert path.read_bytes() == expected
    assert set(tmp_path.iterdir()) == {path}
