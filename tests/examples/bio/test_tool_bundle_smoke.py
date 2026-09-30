"""Configuration success must not be reported as runtime acceptance."""

import hashlib
import json
import os

import pytest

from examples.bio.tool_bundle_smoke import main
from tests.examples.bio.test_tool_bundle_config import config_payload


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="FIFO check requires POSIX")
def test_preflight_rejects_fifo_without_waiting_for_a_writer(tmp_path, capsys):
    pipe = tmp_path / "snapshot.pipe"
    os.mkfifo(pipe)
    raw = config_payload()
    raw["retrieval"]["snapshot"]["path"] = str(pipe)
    config = tmp_path / "bundle.json"
    config.write_text(json.dumps(raw))
    assert main(["--check-config", str(config)]) == 2
    assert json.loads(capsys.readouterr().out)["status"] == "configuration_failed"


def test_malformed_yaml_returns_failure_without_private_paths(tmp_path, capsys):
    config = tmp_path / "private.yaml"
    config.write_text("task_id: [")
    assert main(["--check-config", str(config)]) == 2
    report = capsys.readouterr().out
    assert json.loads(report)["status"] == "configuration_failed"
    assert str(tmp_path) not in report


def test_preflight_verifies_relative_bytes_and_reports_its_limit(tmp_path, capsys):
    payload = b"captured bytes"
    (tmp_path / "snapshot.jsonl").write_bytes(payload)
    raw = config_payload()
    raw["retrieval"]["snapshot"] = {
        "path": "snapshot.jsonl",
        "digest": "sha256:" + hashlib.sha256(payload).hexdigest(),
    }
    config = tmp_path / "bundle.yaml"
    config.write_text(json.dumps(raw))
    assert main(["--check-config", str(config)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["runtime_acceptance"] == "not_run"
    assert report["status"] == "configuration_validated"
    assert "snapshot.jsonl" not in json.dumps(report)

    (tmp_path / "snapshot.jsonl").write_bytes(b"changed")
    assert main(["--check-config", str(config)]) == 2
    assert json.loads(capsys.readouterr().out)["status"] == "configuration_failed"
