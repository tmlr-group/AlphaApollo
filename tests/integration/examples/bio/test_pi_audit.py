"""Prove the launcher exports provider exchanges separately from raw tool returns."""

import hashlib
import json

import pytest

from examples.bio import pi_audit
from examples.bio.pi_audit import GeneDiscoveryPiAuditConfig, export_diana_run, publish_diana_run


def test_export_keeps_compaction_and_exact_tool_context(tmp_path):
    config = GeneDiscoveryPiAuditConfig.from_mapping(
        {"enabled": True, "diana_results_dir": "results"}, tmp_path / "run.yaml"
    )
    audit = config.start(tmp_path)
    session = audit / "pi-test"
    session.mkdir(mode=0o700)
    (session / "task.json").write_text(json.dumps({"task_id": "t", "pi_run_id": "attempt"}))

    original = "fixture text that gets shortened"
    call = {"type": "toolCall", "id": "tool-1", "name": "artifact_get", "arguments": {}}
    text = {"type": "text", "text": "summary"}
    tool_message = {"role": "tool", "tool_call_id": "tool-1", "content": original[:7]}
    sha = hashlib.sha256(json.dumps(tool_message).encode()).hexdigest()
    usage = {"input": 8, "output": 2, "cacheRead": 3, "cacheWrite": 0, "totalTokens": 13}

    def reply(request_id, content, *, kind="message_end", tokens=usage, stop="stop"):
        return {
            "type": kind,
            "requestId": request_id,
            "message": {
                "role": "assistant",
                "content": content,
                "usage": tokens,
                "stopReason": stop,
            },
        }

    def request(request_id, messages, *, kind="generation", **fields):
        return {
            **fields,
            "type": "provider_request",
            "requestId": request_id,
            "kind": kind,
            "payload": {"messages": messages},
        }

    def tool_result(block, *, raw):
        item = {"toolCallId": "tool-1", "content": [{"type": "text", "text": block}]}
        return (
            {"type": "tool_result", **item}
            if raw
            else {"type": "message_end", "message": {"role": "toolResult", **item}}
        )

    events = [
        request(1, [{"role": "user", "content": "synthetic task"}]),
        reply(1, [call], stop="toolUse"),
        tool_result(original, raw=True),
        tool_result(original[:7], raw=False),
        {"type": "provider_message", "sha256": sha, "value": tool_message},
        request(2, [{"sha256": sha}], payload_encoding="message-sha256-v1"),
        reply(2, [{"type": "thinking", "thinking": "Recorded reasoning"}, text]),
        {"type": "session_before_compact", "reason": "threshold"},
        request(3, [{"role": "user", "content": "summarize"}], kind="compaction"),
        reply(3, [text], kind="compaction_response"),
        {"type": "session_compact", "reason": "threshold"},
        request(4, [{"role": "user", "content": "after"}]),
        reply(4, [text], tokens={}),
        request(5, [{"role": "user", "content": "incomplete"}]),
    ]
    raw = "".join(json.dumps(event) + "\n" for event in events)
    (session / "events.jsonl").write_text(raw)
    exported = export_diana_run(audit, config.diana_results_dir)
    assert exported.stat().st_mode & 0o777 == 0o600
    record = json.loads(exported.read_text())
    assert original not in exported.read_text()
    assert record["metadata"]["compact_count"] == 1
    assert record["metadata"]["logical_provider_request_count"] == 5
    artifacts = exported.with_suffix("") / "artifacts"
    assert (artifacts / "attempt/pi-events.jsonl").read_text() == raw
    evidence = json.loads(
        (artifacts / record["artifact_manifest"]["files"]["workflow_evidence"]).read_text()
    )
    trace = evidence["saved_provider_trace"]
    assert trace["identity"]["execution_id"] == record["attempt_id"] == "attempt"
    assert [m["content"] for m in trace["messages"] if m["role"] == "tool"] == [original]
    assert trace["exchanges"][1]["request"]["messages"] == [tool_message]
    assert trace["messages"][trace["exchanges"][1]["message_index"]]["reasoning"] == (
        "Recorded reasoning"
    )
    assert trace["exchanges"][2]["request_source"]["compaction_reason"] == "threshold"
    assert trace["exchanges"][2]["usage"]["prompt_tokens"] == 11
    assert trace["exchanges"][3]["usage"] is None
    assert trace["gaps"] == ["Pi requests without recorded responses: [5]"]


@pytest.mark.parametrize(
    ("repeated", "match"),
    [(True, "recorded more than once"), (False, "unrecorded message")],
)
def test_export_rejects_invalid_message_catalog(tmp_path, repeated, match):
    audit = GeneDiscoveryPiAuditConfig(enabled=True).start(tmp_path)
    session = audit / "pi-test"
    session.mkdir()
    (session / "task.json").write_text(json.dumps({"task_id": "t", "pi_run_id": "attempt"}))
    ref = {"sha256": "a" * 64}
    message = {"type": "provider_message", "value": {"role": "user", "content": "text"}, **ref}
    request = {
        "type": "provider_request",
        "kind": "generation",
        "requestId": 1,
        "payload_encoding": "message-sha256-v1",
        "payload": {"messages": [ref]},
    }
    events = [message, message, request] if repeated else [request]
    (session / "events.jsonl").write_text("".join(json.dumps(row) + "\n" for row in events))
    with pytest.raises(ValueError, match=match):
        export_diana_run(audit, tmp_path / "results")
    assert not (tmp_path / "results" / f"{audit.name}.jsonl").exists()


def test_audit_off_and_invalid_private_destination(tmp_path):
    assert GeneDiscoveryPiAuditConfig().start(tmp_path) is None
    with pytest.raises(ValueError, match="requires enabled audit"):
        GeneDiscoveryPiAuditConfig.from_mapping(
            {"diana_results_dir": "results"}, tmp_path / "run.yaml"
        )
    public = tmp_path / "public"
    public.mkdir()
    public.chmod(0o755)
    with pytest.raises(ValueError, match="mode 0700"):
        GeneDiscoveryPiAuditConfig(enabled=True, directory=public).start(tmp_path)
    assert export_diana_run(tmp_path, tmp_path / "results") is None
    assert not (tmp_path / "results").exists()


def test_publish_reuses_matching_artifacts_after_index_write_fails(tmp_path, monkeypatch):
    def build_records(artifacts):
        attempt = artifacts / "attempt"
        attempt.mkdir()
        (attempt / "evidence.json").write_text('{"score":0.5}')
        return [{"artifact_manifest": {"files": {"evidence": "attempt/evidence.json"}}}]

    def fail_index_publication(*args):
        raise OSError("simulated index publication failure")

    with monkeypatch.context() as patch:
        patch.setattr(pi_audit.os, "link", fail_index_publication)
        with pytest.raises(OSError, match="simulated index publication failure"):
            publish_diana_run("run", tmp_path, build_records)

    evidence = tmp_path / "run/artifacts/attempt/evidence.json"
    assert evidence.is_file()
    inode = evidence.stat().st_ino
    assert not (tmp_path / "run.jsonl").exists()

    result = publish_diana_run("run", tmp_path, build_records)
    assert result == tmp_path / "run.jsonl"
    assert result.stat().st_mode & 0o777 == 0o600
    assert json.loads(result.read_text())["artifact_manifest"]["files"]["evidence"] == (
        "attempt/evidence.json"
    )
    assert evidence.stat().st_ino == inode
    with pytest.raises(FileExistsError):
        publish_diana_run("run", tmp_path, build_records)


def test_publish_rejects_conflicting_artifacts_without_an_index(tmp_path):
    evidence = tmp_path / "run/artifacts/evidence.json"
    evidence.parent.mkdir(parents=True)
    evidence.write_text('{"score":0.5}')

    def build_records(artifacts):
        (artifacts / "evidence.json").write_text('{"score":0.6}')
        return []

    with pytest.raises(FileExistsError):
        publish_diana_run("run", tmp_path, build_records)
    assert not (tmp_path / "run.jsonl").exists()
    assert evidence.read_text() == '{"score":0.5}'
