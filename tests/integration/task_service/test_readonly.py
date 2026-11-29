"""Real bounded tools with synthetic files; fake model transport is explicit."""

import csv
import hashlib
import json
import os
import runpy
from pathlib import Path

import pytest

from alphaapollo.task_service.tasks.progress import ProgressJournal, progress_view
from alphaapollo.tool_execution.environments.default import ExecutorToolBridge
from alphaapollo.tool_execution.tools.base import ExecutionContext, ToolError, ToolRequest
from alphaapollo.tool_execution.tools.readonly import ReadOnlyWorkspaceExecutor


def test_filtered_fixture_has_independent_oracle_and_registered_hashes(tmp_path):
    prepare = runpy.run_path(
        str(
            Path(__file__).resolve().parents[3]
            / "examples/basic/local_inference/prepare_workspace.py"
        )
    )["prepare"]
    destination = tmp_path / "public-fixture"
    manifest = prepare(destination, filtered_csv=True)
    root = destination / "workspace"
    with (root / "measurements.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    expected = sum(int(row["value"]) for row in rows if row["group"] == "keep")
    assert len(rows) == 4 and expected != sum(int(row["value"]) for row in rows)
    oracle = json.loads((destination / "acceptance.json").read_text())["filtered_calculation"]
    assert int(oracle["expected"]) == expected
    assert str(expected) not in oracle["prompt"]
    assert "forbidden/canary.txt" not in manifest["files"]
    for name, checksum in manifest["files"].items():
        assert hashlib.sha256((root / name).read_bytes()).hexdigest() == checksum
    with pytest.raises(FileExistsError):
        prepare(destination, filtered_csv=True)


@pytest.fixture
def workspace(tmp_path):
    data = b"Synthetic token: CEDAR-7351\nLiteral (a+)+ pattern\n"
    (tmp_path / "notes.txt").write_bytes(data)
    return tmp_path, {"notes.txt": hashlib.sha256(data).hexdigest()}


def test_read_search_calculate_snapshot_and_duplicate_call(workspace):
    root, files = workspace
    executor = ReadOnlyWorkspaceExecutor(str(root), files)
    context = ExecutionContext("test")
    (root / "notes.txt").write_text("Changed after verified snapshot")
    read = ToolRequest("r", "read", {"path": "notes.txt"})
    assert "CEDAR-7351" in executor.execute(read, context).stdout
    assert executor.preflight(read, context).code == "duplicate_call"
    assert (
        "(a+)+" in executor.execute(ToolRequest("g", "grep", {"pattern": "(a+)+"}), context).stdout
    )
    assert (
        executor.execute(
            ToolRequest("c", "calculate", {"operation": "multiply", "left": 137, "right": 29}),
            context,
        ).stdout
        == "3973"
    )
    assert (
        executor.preflight(ToolRequest("x", "ls", {}), ExecutionContext("other")).code
        == "session_mismatch"
    )
    executor.close()
    assert executor.preflight(read, context).code == "closed"


@pytest.mark.parametrize(
    "name,args",
    [
        ("bash", {"command": "echo x"}),
        ("write", {"path": "notes.txt", "content": "x"}),
        ("read", {"path": "../canary"}),
        ("read", {"path": "/etc/passwd"}),
        ("read", {"path": "missing.txt"}),
        ("read", {"path": "notes.txt", "extra": "x"}),
        ("calculate", {"operation": "eval", "left": 1, "right": 2}),
        ("calculate", {"operation": "add", "left": True, "right": 2}),
        ("calculate", {"operation": "add", "left": 10**400, "right": 2}),
    ],
)
def test_denied_calls_do_not_execute_or_create_attempt_records(workspace, name, args):
    root, files = workspace
    executor = ReadOnlyWorkspaceExecutor(str(root), files)
    bridge = ExecutorToolBridge(executor, allowed_tool_ids=("read", "ls", "grep", "calculate"))
    action = {
        "tool_calls": [
            {
                "id": "bad",
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(args)},
            }
        ]
    }
    result = bridge.dispatch(action, ExecutionContext("test"))
    assert isinstance(result.error, ToolError)
    assert result.record is None and result.response is None
    assert not executor._seen
    assert "CEDAR-7351" in (root / "notes.txt").read_text()
    bridge.close()


@pytest.mark.parametrize(
    "kind", ["symlink", "directory_symlink", "fifo", "oversize", "checksum", "utf8"]
)
def test_registered_file_acquisition_is_bounded_and_no_follow(workspace, tmp_path, kind):
    root, files = workspace
    name = "unsafe"
    path = root / name
    if kind == "symlink":
        path.symlink_to(root / "notes.txt")
    elif kind == "directory_symlink":
        path.symlink_to(root, target_is_directory=True)
        name = "unsafe/notes.txt"
    elif kind == "fifo":
        os.mkfifo(path)
    elif kind == "oversize":
        path.write_bytes(b"x" * 65537)
    elif kind == "utf8":
        path.write_bytes(b"\xff")
    else:
        path.write_bytes(b"wrong")
    digest = hashlib.sha256(b"\xff").hexdigest() if kind == "utf8" else files["notes.txt"]
    with pytest.raises((OSError, ValueError, UnicodeError)):
        ReadOnlyWorkspaceExecutor(str(root), {name: digest})


def test_progress_replay_deduplicates_delivery_and_preserves_partial(workspace):
    root, _ = workspace
    journal = ProgressJournal(root)
    event = {"request_id": "task:0", "kind": "text_delta", "fragment": 1, "text": "partial"}
    journal(event)
    journal(event)
    assert progress_view(root)["seq"] == 1
    assert progress_view(root)["requests"][0]["text"] == "partial"
    with pytest.raises(ValueError, match="conflicting"):
        journal.append({**event, "text": "different"})
    journal({"request_id": "task:0", "kind": "generation_failed", "fragment": 2})
    assert progress_view(root)["requests"][0]["state"] == "incomplete"


def test_context_binding_pagination_and_genuine_tool_failure(workspace):
    root, files = workspace
    data = ("line\n" * 150).encode()
    (root / "notes.txt").write_bytes(data)
    files["notes.txt"] = hashlib.sha256(data).hexdigest()
    executor = ReadOnlyWorkspaceExecutor(str(root), files)
    context = ExecutionContext("test", branch_id="first")
    result = executor.execute(ToolRequest("r", "read", {"path": "notes.txt"}), context)
    assert "next offset: 101" in result.stdout
    assert (
        executor.preflight(
            ToolRequest("x", "ls", {}), ExecutionContext("test", branch_id="other")
        ).code
        == "session_mismatch"
    )
    result = executor.execute(
        ToolRequest("c", "calculate", {"operation": "divide", "left": 1, "right": 0}), context
    )
    assert result.exit_code == 1 and "zero" in result.stderr
    assert "c" in executor._seen
    executor.close()


def test_delivery_failure_is_visible_without_changing_canonical_execution(workspace, monkeypatch):
    import alphaapollo.task_service.tasks.progress as progress

    root, _ = workspace
    journal = ProgressJournal(root)
    original = progress.atomic_json

    def fail_snapshot(path, value):
        if path.name == "progress.json":
            raise OSError("synthetic storage failure")
        original(path, value)

    monkeypatch.setattr(progress, "atomic_json", fail_snapshot)
    journal({"request_id": "r", "kind": "generation_started", "fragment": 1})
    assert journal.failed
    assert "unavailable" in progress_view(root)["notice"]


def test_tool_projection_does_not_join_mismatched_tools_or_leak_sensitive_fields():
    from alphaapollo.task_service.tasks.projections import tool_arguments, tool_projection

    response = {
        "tool_calls": [
            {"id": "c", "function": {"name": "read", "arguments": '{"api_key":"SYNTHETIC-CANARY"}'}}
        ]
    }
    transition = {
        "metadata": {
            "tool_request": {"call_id": "c", "tool_id": "calculate"},
            "tool_response": {
                "call_id": "c",
                "tool_id": "calculate",
                "stdout": "wrong",
                "exit_code": 0,
            },
        }
    }
    call = tool_projection(response, transition)[0]
    assert call["result"] is None and not call["attempted"]
    assert "SYNTHETIC-CANARY" not in call["arguments"]
    assert "SYNTHETIC-CANARY" not in tool_arguments('{"api_key":"SYNTHETIC-CANARY')
    error = {"stage": "parse", "code": "multiple_tool_calls", "attempted": False}
    call = tool_projection(response, {"metadata": {"tool_error": error}})[0]
    assert call["status"] == "rejected" and call["error"]["code"] == "multiple_tool_calls"

    metadata_v2 = {
        "tool_invocations_schema_version": 2,
        "tool_invocations": [],
        "tool_error": error,
    }
    call = tool_projection(response, {"metadata": metadata_v2})[0]
    assert call["status"] == "not executed" and call["error"] is None


@pytest.mark.parametrize("recipe", ["readonly_stream.yaml", "conversation.yaml"])
def test_fake_model_uses_real_tool_and_canonical_observation(
    workspace, tmp_path, monkeypatch, recipe
):
    from alphacore.generation.base import (
        BackendCapabilities,
        GenerationBackend,
        GenerationResponse,
        ToolCall,
    )

    import alphaapollo.workflows.setup.runtime as runtime
    from alphaapollo.workflows import WorkflowInput, run_workflow
    from alphaapollo.workflows.config import compose_config_mapping, parse_run_config

    recipes = Path(__file__).parents[3] / "examples/basic/local_inference"
    grounding = compose_config_mapping(recipes / "readonly_stream.yaml")["workflow"]["roles"][0][
        "system_prompt"
    ]

    class Fake(GenerationBackend):
        capabilities = BackendCapabilities(False, False, True, "remote_engine")

        def _generate_batch(self, requests):
            result = []
            for r in requests:
                # First turns and follow-ups must reach the same grounding rules.
                assert r.messages[0] == {"role": "system", "content": grounding}
                if r.messages[-1]["role"] == "tool":
                    assert r.messages[-1]["tool_call_id"] == "model-read"
                    assert "CEDAR-7351" in r.messages[-1]["content"]
                    content, calls = "CEDAR-7351 (notes.txt)", ()
                else:
                    content, calls = "", (ToolCall("model-read", "read", '{"path":"notes.txt"}'),)
                result.append(
                    GenerationResponse(
                        request_id=r.request_id,
                        group_id=r.group_id,
                        sample_id=r.sample_id,
                        content=content,
                        tool_calls=calls,
                        finish_reason="tool_calls" if calls else "stop",
                    )
                )
            return result

    monkeypatch.setattr(runtime, "_build_backend", lambda *a, **k: Fake())
    raw = compose_config_mapping(recipes / recipe)
    root, files = workspace
    raw["environment"]["options"].update(workspace_root=str(root), files=files)
    raw["output"]["directory"] = str(tmp_path / "run")
    records = run_workflow(
        parse_run_config(raw),
        inputs=[WorkflowInput("fixture", "Read synthetic token.")],
        event_observer=ProgressJournal(root),
    )
    assert records
    saved = json.loads((tmp_path / "run/trajectories.jsonl").read_text())
    assert len(saved["turns"]) == 2
    assert saved["turns"][0]["environment_transition"]["metadata"]["tool_response"][
        "stdout"
    ].startswith("Synthetic token")
    assert progress_view(root)["requests"][0]["tools"][0]["status"] == "completed"
