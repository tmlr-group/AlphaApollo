from __future__ import annotations

import os
from pathlib import Path

import pytest

from alphaapollo.common.environment import (
    AgentEnvironment,
    EnvironmentCaptureKind,
    EnvironmentTrajectoryReader,
    GatewayToolBridge,
    TrajectoryEnvironmentEventSink,
)
from alphaapollo.common.execution import ArtifactStore, ExecutionRuntime, ToolGateway
from alphaapollo.common.trajectory import TrajectoryStore


@pytest.mark.skipif(
    os.environ.get("ALPHAAPOLLO_RUN_REAL_PODMAN") != "1",
    reason="set ALPHAAPOLLO_RUN_REAL_PODMAN=1 on a rootless-Podman host",
)
def test_real_environment_gateway_podman_round_trip_is_captured(tmp_path: Path) -> None:
    artifacts = ArtifactStore(tmp_path / "artifacts")
    store = TrajectoryStore(
        jsonl_path=tmp_path / "events.jsonl",
        artifacts=artifacts,
    )
    gateway = ToolGateway(runtime=ExecutionRuntime(artifact_store=artifacts))
    env = AgentEnvironment(
        tool_bridge=GatewayToolBridge(gateway),
        event_sink=TrajectoryEnvironmentEventSink(store),
        execution_mode="isolated",
        tool_timeout_s=30,
    )
    env.init(
        session_id="real-podman-environment-smoke",
        actor="solver",
        branch_id="aime-60/solver",
        workspace_snapshot_ref="solver-workspace-ref",
        initial_observation="Compute six times seven.",
        episode_context={
            "runtime_snapshot": {
                "task": "aime-smoke",
                "model": "fixture",
                "budget": 30,
            },
        },
    )

    tool_step = env.step("<python_code>6 * 7</python_code>")
    final_step = env.step("The answer is 42.")
    env.close()

    assert tool_step["done"] is False
    assert '"stdout": "42\\n"' in tool_step["observations"]
    assert final_step["done"] is True
    assert final_step["observations"] == "The answer is 42."

    view = EnvironmentTrajectoryReader(store).read_session("real-podman-environment-smoke")
    response = view.records_of(EnvironmentCaptureKind.TOOL_RESPONSE)[0].content
    assert response["attempted"] is True
    assert response["record"]["tool_id"] == "python"
    assert response["record"]["stdout"] == "42\n"
    assert response["record"]["sandbox"] == {
        "actor": "solver",
        "branch_id": "aime-60/solver",
        "effective_timeout_s": 30.0,
        "kind": "podman",
        "mode": "isolated",
        "network": False,
        "session_id": "real-podman-environment-smoke",
        "workspace_root": "/workspace",
        "workspace_snapshot_ref": "solver-workspace-ref",
    }
    model_input = view.records_of(EnvironmentCaptureKind.MODEL_INPUT)[0]
    assert model_input.content["episode_context"]["runtime_snapshot"] == {
        "task": "aime-smoke",
        "model": "fixture",
        "budget": 30,
    }
    store.close()
