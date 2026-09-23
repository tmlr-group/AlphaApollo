"""Constructed providers/backends through real boundary and persistence code."""

from __future__ import annotations

import json
from threading import Event, Thread

import pytest

from alphaapollo.common.execution import ExecutionContext, ToolRequest
from alphaapollo.common.execution.robotics.evidence import ExecutionJournal, execution_scope
from alphaapollo.common.execution.tools.robotics.vla import VLAActTool, VLARequest
from alphaapollo.common.execution.workspace import ArtifactStore
from alphaapollo.common.generation.vla.adapters.libero_openpi import (
    LiberoOpenPIAdapter,
    LiberoOpenPIAdapterError,
)
from alphaapollo.reasoning.robotics.methods._agentic.vla_provider import AgenticVLAProvider
from tests.common.execution.tools.test_robotics_semantic import _Backend, _episode, _VLAProvider
from tests.common.generation.vla.test_libero_openpi import (  # noqa: F401
    _FakePolicy,
    _observation,
    image_tools_stub,
)
from tests.reasoning.robotics.test_interaction import _action, _started_interaction


def test_handler_entry_records_input_failure_without_provider_call():
    provider = _VLAProvider()
    tool = VLAActTool(provider=provider, episode=_episode(_Backend()))
    journal = ExecutionJournal("environment")
    with execution_scope(journal, "environment/request/1"), pytest.raises(KeyError):
        tool.execute(
            ToolRequest(call_id="same", tool_id="vla_act", arguments={}),
            ExecutionContext(session_id="s"),
        )
    [row] = journal.snapshot()["occurrences"]
    assert row["kind"] == "handler" and row["status"] == "raised"
    assert row["parent_id"] == "environment/request/1"
    assert not provider.requests


@pytest.mark.parametrize(
    "failure,expected_kinds", [("prepare", ["adapter"]), ("decode", ["adapter", "policy_client"])]
)
@pytest.mark.usefixtures("image_tools_stub")
def test_adapter_distinguishes_preparation_and_returned_policy_decode_failure(
    tmp_path, failure, expected_kinds
):
    store = ArtifactStore(tmp_path / "artifacts")
    policy = _FakePolicy(output={})
    observation = _observation(store)
    adapter = LiberoOpenPIAdapter(policy=policy, load_artifact=store.get)
    if failure == "prepare":
        adapter = LiberoOpenPIAdapter(policy=policy, load_artifact=lambda _: b"wrong digest")
    journal = ExecutionJournal("episode")
    with execution_scope(journal, "episode/driver/0"), pytest.raises(LiberoOpenPIAdapterError):
        adapter.infer(observation=observation, prompt="public task")
    rows = journal.snapshot()["occurrences"]
    assert [r["kind"] for r in rows] == expected_kinds
    assert rows[0]["status"] == "raised"
    if failure == "decode":
        assert rows[1]["status"] == "returned"
        assert len(policy.inputs) == 1
    else:
        assert not policy.inputs


@pytest.mark.usefixtures("image_tools_stub")
def test_inference_worker_captures_scope_and_snapshot_ignores_late_return(tmp_path):
    store = ArtifactStore(tmp_path / "artifacts")
    entered, release = Event(), Event()
    policy = _FakePolicy()
    infer = policy.infer

    def blocked(inputs):
        entered.set()
        assert release.wait(5)
        return infer(inputs)

    policy.infer = blocked
    provider = AgenticVLAProvider(
        adapter=LiberoOpenPIAdapter(policy=policy, load_artifact=store.get),
        prediction_horizon=10,
        replan_steps=2,
    )
    journal = ExecutionJournal("environment")
    try:
        with execution_scope(journal, "environment/request/1"), pytest.raises(TimeoutError):
            provider.predict(VLARequest("task", _observation(store), 2, timeout_s=0.05))
        assert entered.is_set()
        snapshot = journal.snapshot()
        assert [row["status"] for row in snapshot["occurrences"]] == ["pending", "pending"]
        serialized = json.dumps(snapshot)
    finally:
        release.set()
    assert json.dumps(snapshot) == serialized


def test_native_entry_is_visible_while_backend_is_pending_and_snapshot_is_detached():
    interaction, backend = _started_interaction()
    journal = ExecutionJournal("episode")
    interaction._execution_journal = journal
    entered, release = Event(), Event()
    execute = backend.execute
    errors = []

    def blocked(action):
        entered.set()
        assert release.wait(5)
        return execute(action)

    backend.execute = blocked

    def run():
        try:
            with execution_scope(journal, "episode/driver/0"):
                interaction.execute_policy(_action())
        except BaseException as error:
            errors.append(error)

    worker = Thread(target=run)
    worker.start()
    try:
        assert entered.wait(5)
        snapshot = journal.snapshot()
        [row] = snapshot["occurrences"]
        assert row["status"] == "pending" and row["backend_entered"] is True
        assert row["steps_after"] is None
    finally:
        release.set()
        worker.join(5)
    assert not worker.is_alive() and not errors
    assert snapshot["occurrences"][0]["status"] == "pending"
    assert journal.snapshot()["occurrences"][0]["status"] == "returned"


def test_mcp_action_uses_local_client_identity_and_keeps_return_before_decode_failure():
    from alphaapollo.common.execution.tools.robotics.mcp import MCPProviderError, MCPVLAProvider
    from tests.common.execution.tools.test_robotics_semantic import (
        _MCPClient,
        _MCPResult,
        _public_observation,
    )

    payload = {
        "actions": [
            {
                "kind": "joint_delta",
                "arguments": {"values": [0.1]},
                "provenance": {"inference_execution": {"occurrence_id": "forged"}},
            }
        ],
    }
    provider = MCPVLAProvider(
        client=_MCPClient(_MCPResult(structured_content=payload)), provider="fixture"
    )
    journal = ExecutionJournal("environment")
    request = VLARequest("public task", _public_observation(), 1)
    with execution_scope(journal, "environment/occurrence/provider"):
        result = provider.predict(request)
    action = result.actions[0].to_dict()
    assert action["provenance"]["inference_execution"] == {
        "execution_id": "environment",
        "occurrence_id": "environment/occurrence/1",
    }
    assert action["provenance"]["chunk_index"] == 0
    assert journal.snapshot()["occurrences"][0]["exposed_action_count"] == 1
    payload["actions"] = "invalid"
    with (
        execution_scope(journal, "environment/occurrence/provider"),
        pytest.raises(MCPProviderError),
    ):
        provider.predict(request)
    assert journal.snapshot()["occurrences"][1]["status"] == "returned"
