import json

import pytest

from alphaapollo.workbench.projection import project_run
from alphaapollo.workbench.storage import MAX_FILE_BYTES, read_bytes


def test_canonical_projection_excludes_private_fields_and_preserves_unknown_usage(evidence):
    path = evidence / "trajectories.jsonl"
    row = json.loads(path.read_text())
    row["turns"][0]["generation_response"]["usage"] = {}
    path.write_text(json.dumps(row))
    result = project_run(evidence)
    assert result["complete"]
    assert result["outputs"][0]["text"] == "<script>untrusted</script> 5"
    assert result["trajectory"][0]["output"] == "<script>untrusted</script> 5"
    assert "CANARY" not in json.dumps(result)
    assert all(value is None for value in result["usage"].values())


@pytest.mark.parametrize(
    "filename", ["workflow_results.jsonl", "trajectories.jsonl", "local-run.json"]
)
def test_incomplete_or_malformed_evidence_is_not_completed(evidence, filename):
    (evidence / filename).write_text("{truncated")
    view = project_run(evidence)
    assert not view["complete"]
    assert "malformed" in view["notices"][0]


def test_duplicate_trajectory_cannot_double_usage(evidence):
    path = evidence / "trajectories.jsonl"
    path.write_text(path.read_text() * 2)
    assert not project_run(evidence)["complete"]


def test_excessive_json_nesting_is_a_notice(evidence):
    (evidence / "local-run.json").write_text("[" * 5000 + "0" + "]" * 5000)
    assert not project_run(evidence)["complete"]


def test_unsupported_schema_and_dangling_reference_fail_closed(evidence):
    path = evidence / "workflow_results.jsonl"
    row = json.loads(path.read_text())
    row["workflow_result_schema_version"] = 999
    path.write_text(json.dumps(row))
    assert not project_run(evidence)["complete"]
    row["workflow_result_schema_version"] = 1
    row["trajectory_refs"] = ["missing"]
    path.write_text(json.dumps(row))
    assert not project_run(evidence)["complete"]


@pytest.mark.parametrize(
    "name", ["../secret", "/etc/passwd", "link", "linked_dir/secret", "oversized"]
)
def test_artifact_reads_reject_unsafe_references(tmp_path, name):
    root = tmp_path / "root"
    root.mkdir()
    (tmp_path / "secret").write_text("CANARY")
    (root / "link").symlink_to(tmp_path / "secret")
    (root / "linked_dir").symlink_to(tmp_path, target_is_directory=True)
    (root / "oversized").write_bytes(b"x" * (MAX_FILE_BYTES + 1))
    with pytest.raises((ValueError, OSError)):
        read_bytes(root, name)


def test_read_is_read_only(evidence):
    path = evidence / "local-run.json"
    before = path.stat()
    assert read_bytes(evidence, path.name)
    after = path.stat()
    assert (before.st_mtime_ns, before.st_mode) == (after.st_mtime_ns, after.st_mode)


def test_nested_values_cannot_bypass_projection(evidence):
    path = evidence / "local-run.json"
    row = json.loads(path.read_text())
    row["config_digest"] = {"api_key": "NESTED_CANARY"}
    row["effective_configuration"]["runtimes"]["solver"]["options"]["model"] = {
        "private": "NESTED_CANARY"
    }
    path.write_text(json.dumps(row))
    assert "NESTED_CANARY" not in json.dumps(project_run(evidence))


@pytest.mark.parametrize("mode", ["version", "empty", "oversized"])
def test_invalid_trajectory_cannot_publish_partial_accounting(evidence, mode):
    path = evidence / "trajectories.jsonl"
    row = json.loads(path.read_text())
    if mode == "version":
        row["agent_trajectory_schema_version"] = 999
    elif mode == "empty":
        row["turns"] = []
    else:
        row["turns"] *= 129
    path.write_text(json.dumps(row))
    view = project_run(evidence)
    assert not view["complete"] and view["usage"] is None
