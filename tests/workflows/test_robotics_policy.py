"""Retained operator policy behavior through independent Robotics composition."""

from types import SimpleNamespace

import pytest

from alphaapollo.common.execution.robotics import RobotAction
from alphaapollo.common.execution.tools.robotics import VLAResult
from alphaapollo.workflows._resources import runtime as runtime_resources
from alphaapollo.workflows._robotics import providers, resources
from alphaapollo.workflows._robotics.config import parse_robotics_run_config
from alphaapollo.workflows.config import ConfigError
from tests.reasoning.robotics.methods.test_workflow_session import _call, _Generation, _interaction
from tests.workflows.test_robotics_provider_grants import _perception_config
from tests.workflows.test_robotics_resources import _agent_raw_config


def _config(tmp_path):
    raw = _agent_raw_config(tmp_path, ["vla_act", "finish"])
    raw["deployment"] = None
    raw["policy"] = {
        "type": "fake",
        "options": {"actions": [{"kind": "continuous", "arguments": {"values": [0] * 7}}]},
    }
    raw["environment"]["options"]["backend"] = {
        "type": "fake",
        "options": {"initial_observation": {"state": {}}, "transitions": []},
    }
    raw["runtimes"]["robot_agent"]["options"]["max_turns"] = 3
    return raw


@pytest.mark.parametrize("failure", [None, RuntimeError("VLA service unreachable")])
def test_partial_policy_chunks_and_recoverable_failures_keep_episode_alive(
    tmp_path, monkeypatch, failure
):
    raw = _config(tmp_path)
    calls, closed = [], []

    def predict(request):
        calls.append(request)
        if len(calls) == 1 and failure is not None:
            raise failure
        return VLAResult(
            actions=(RobotAction(kind="continuous", arguments={"values": [0] * 7}),),
            provider="operator",
        )

    provider = SimpleNamespace(predict=predict, close=lambda: closed.append(True))
    monkeypatch.setattr(providers, "_robotics_vla_provider", lambda *a, **k: provider)
    generation = _Generation([_call("vla_act", instruction="move", max_actions=1)] * 2)
    monkeypatch.setattr(runtime_resources, "_build_backend", lambda *a, **k: generation)
    interaction, backend = _interaction(success_after=1)
    try:
        with resources.compose_robotics_evaluation_resources(
            parse_robotics_run_config(raw)
        ) as owned:
            outcome = owned.evaluation_method.run_episode(interaction)
            assert owned.fatal_error is None
            assert interaction.fatal_error is None
            assert backend.steps_used == 1
            assert len(calls) == (2 if failure else 1)
            assert outcome.termination_reason == "task_success"
    finally:
        backend.close()
    assert closed == [True]


def test_policy_is_closed_when_runtime_construction_fails(tmp_path, monkeypatch):
    closed = []
    monkeypatch.setattr(
        providers,
        "_robotics_vla_provider",
        lambda *a, **k: SimpleNamespace(close=lambda: closed.append(True)),
    )

    def fail(*a, **k):
        raise RuntimeError("model startup failed")

    monkeypatch.setattr(runtime_resources, "_build_runtime", fail)
    with pytest.raises(RuntimeError, match="model startup failed"):
        resources.compose_robotics_evaluation_resources(
            parse_robotics_run_config(_config(tmp_path))
        )
    assert closed == [True]


def test_provider_free_workflow_runs_without_constructing_policy(tmp_path, monkeypatch):
    raw = _perception_config(tmp_path, "evaluation_workflow", None)
    raw["deployment"] = None
    raw["runtimes"]["robot_agent"]["options"]["tools"] = []
    raw["driver"]["options"] = {"max_turns": 4}
    raw["workflow"]["roles"][0]["tools"] = ["view_env_state", "finish"]

    def forbidden(*a, **k):
        pytest.fail("provider-free Workflow must not acquire a VLA service")

    monkeypatch.setattr(providers, "_robotics_vla_provider", forbidden)
    generation = _Generation(
        [_call("view_env_state"), _call("finish", status="stuck", summary="observed")]
    )
    monkeypatch.setattr(runtime_resources, "_build_backend", lambda *a, **k: generation)
    interaction, backend = _interaction()
    try:
        with resources.compose_robotics_evaluation_resources(
            parse_robotics_run_config(raw)
        ) as owned:
            outcome = owned.evaluation_method.run_episode(interaction)
            assert outcome.usage["agent_turns"] == 2
            assert backend.steps_used == 0
    finally:
        backend.close()


def test_two_policy_authorities_are_rejected(tmp_path):
    raw = _config(tmp_path)
    raw["deployment"] = {"type": "openpi"}
    with pytest.raises(ConfigError, match="mutually exclusive"):
        parse_robotics_run_config(raw)


def test_operator_policy_timeout_quarantines_without_retry(tmp_path, monkeypatch):
    import threading

    calls, closed = [], threading.Event()

    def predict(request):
        calls.append(request)
        raise TimeoutError("uncertain policy inference")

    monkeypatch.setattr(
        providers,
        "_robotics_vla_provider",
        lambda *a, **k: SimpleNamespace(predict=predict, close=closed.set),
    )
    generation = _Generation([_call("vla_act", instruction="move", max_actions=1)] * 2)
    monkeypatch.setattr(runtime_resources, "_build_backend", lambda *a, **k: generation)
    interaction, backend = _interaction()
    try:
        with resources.compose_robotics_evaluation_resources(
            parse_robotics_run_config(_config(tmp_path))
        ) as owned:
            from alphaapollo.reasoning.robotics.methods.agentic import AgenticRunFailure

            with pytest.raises(AgenticRunFailure, match="uncertain policy inference"):
                owned.evaluation_method.run_episode(interaction)
            assert owned.fatal_error is not None
            assert interaction.fatal_error is not None
            assert closed.wait(2)
            assert len(calls) == 1
            assert backend.steps_used == 0
    finally:
        backend.close()


@pytest.mark.parametrize("compatible", [True, False])
def test_mcp_composition_checks_live_layout_before_prediction(tmp_path, monkeypatch, compatible):
    from alphaapollo.common.execution.robotics import RobotActionCapabilities
    from alphaapollo.common.execution.tools.robotics import mcp
    from alphaapollo.common.generation.vla.adapters.libero_openpi import LIBERO_OPENPI_ACTION_LAYOUT

    calls, closed = [], []

    class Client:
        def __init__(self, *args, **kwargs):
            pass

        def call_tool(self, name, arguments, **kwargs):
            calls.append(name)
            return {"actions": [{"kind": "continuous", "arguments": {"values": [0] * 7}}]}

        def close(self):
            closed.append(True)

    monkeypatch.setattr(mcp, "StreamableHTTPMCPClient", Client)
    raw = _config(tmp_path)
    layout = LIBERO_OPENPI_ACTION_LAYOUT.to_dict()
    if not compatible:
        layout["components"][0]["frame"] = "robot_base"
    raw["policy"] = {
        "type": "mcp",
        "options": {
            "endpoint": "http://fixture.invalid/mcp",
            "provider": "fixture",
            "action_layout": layout,
        },
    }
    generation = _Generation(
        [
            _call("vla_act", instruction="move", max_actions=1),
            _call("finish", status="stuck", summary="refused"),
        ]
    )
    monkeypatch.setattr(runtime_resources, "_build_backend", lambda *a, **k: generation)
    interaction, backend = _interaction(success_after=1)
    backend.action_capabilities = lambda: RobotActionCapabilities(
        native_layout=LIBERO_OPENPI_ACTION_LAYOUT
    )
    try:
        with resources.compose_robotics_evaluation_resources(
            parse_robotics_run_config(raw)
        ) as owned:
            owned.evaluation_method.run_episode(interaction)
            assert len(calls) == int(compatible)
            assert backend.steps_used == int(compatible)
    finally:
        backend.close()
    assert closed == [True]
