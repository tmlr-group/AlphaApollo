"""Result publication failures in the standalone in-container Bio entrypoint."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import subprocess
import sys
from importlib.resources import files
from pathlib import Path

import pytest


def _request(workspace):
    inputs = workspace / "inputs"
    inputs.mkdir()
    content = b"{}"
    (inputs / "payload.json").write_bytes(content)
    request = {
        "schema_version": 1,
        "tool_id": "echo",
        "call_id": "call-1",
        "inputs": [
            {
                "logical_name": "payload",
                "relative_path": "inputs/payload.json",
                "sha256": hashlib.sha256(content).hexdigest(),
                "media_type": "application/json",
            }
        ],
        "arguments": {"value": "µ"},
    }
    path = workspace / "request.json"
    path.write_text(json.dumps(request), encoding="utf-8")
    return ["container_entrypoint.py", str(path), str(workspace / "result.json")]


def _entrypoint_path():
    return files("alphaapollo").joinpath("domains/bio/tools/container_entrypoint.py")


@pytest.mark.parametrize("failure", ["partial-write", "replace"])
@pytest.mark.parametrize("existing_result", [False, True])
def test_failed_publication_preserves_result_cleans_staging_and_allows_retry(
    tmp_path, monkeypatch, failure, existing_result
):
    spec = importlib.util.spec_from_file_location("bio_entrypoint", _entrypoint_path())
    entrypoint = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(entrypoint)
    monkeypatch.setattr(entrypoint, "WORKSPACE", tmp_path)
    argv = _request(tmp_path)
    result = tmp_path / "result.json"
    committed = b'{"previous":true}'
    if existing_result:
        result.write_bytes(committed)
    original_write = Path.write_text

    def fail_write(path, text, *args, **kwargs):
        original_write(path, text[:5], *args, **kwargs)
        raise OSError("injected result write failure")

    def fail_replace(*args, **kwargs):
        raise OSError("injected result replacement failure")

    with monkeypatch.context() as scoped:
        if failure == "partial-write":
            scoped.setattr(Path, "write_text", fail_write)
        else:
            scoped.setattr(entrypoint.os, "replace", fail_replace)
        with pytest.raises(OSError, match="injected result"):
            entrypoint.main(argv)

    expected_paths = {tmp_path / "inputs", tmp_path / "request.json"}
    if existing_result:
        assert result.read_bytes() == committed
        expected_paths.add(result)
    else:
        assert not result.exists()
    assert set(tmp_path.iterdir()) == expected_paths
    entrypoint.main(argv)
    assert result.read_bytes() == (
        b'{"call_id":"call-1","data":{"arguments":{"value":"\\u00b5"}},'
        b'"outputs":[],"schema_version":1,"status":"ok","tool_id":"echo"}'
    )
    assert set(tmp_path.iterdir()) == {tmp_path / "inputs", tmp_path / "request.json", result}


def test_entrypoint_runs_from_staged_file_with_only_the_standard_library(tmp_path):
    staged = tmp_path / "container_entrypoint.py"
    staged.write_bytes(_entrypoint_path().read_bytes())
    argv = _request(tmp_path)
    script = """
import runpy, sys
from pathlib import Path
namespace = runpy.run_path(sys.argv[1])
main = namespace["main"]
main.__globals__["WORKSPACE"] = Path(sys.argv[2])
main(sys.argv[1:2] + sys.argv[3:])
assert not any(name.startswith(("alphaapollo", "alphacore")) for name in sys.modules)
"""
    completed = subprocess.run(
        [sys.executable, "-I", "-S", "-B", "-c", script, str(staged), str(tmp_path), *argv[1:]],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert completed.returncode == 0, completed.stderr
    payload = json.loads((tmp_path / "result.json").read_bytes())
    assert payload == {
        "schema_version": 1,
        "tool_id": "echo",
        "call_id": "call-1",
        "status": "ok",
        "outputs": [],
        "data": {"arguments": {"value": "µ"}},
    }
    assert not (tmp_path / "result.tmp").exists()
