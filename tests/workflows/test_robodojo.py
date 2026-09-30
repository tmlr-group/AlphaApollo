"""Exercise actual Workflow composition with constructed native RPC replies."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from omegaconf import OmegaConf

from alphaapollo.common.environment.base import EnvironmentContext
from alphaapollo.workflows._robotics.environment import (
    _robotics_environment,
    _validate_robotics_environment_options,
)
from alphaapollo.workflows.config import ConfigError, parse_run_config
from alphaapollo.workflows.resources import _runtime_tool_schemas, validate_composition_config
from tests.common.execution.robotics.test_robodojo_backend import (
    ROBODOJO_REVISION,
    NativeRPC,
    targets,
)


def options(tmp_path):
    return dict(
        artifact_root=str(tmp_path / "artifacts"),
        max_turns=10,
        max_episode_steps=3,
        backend=dict(
            type="robodojo",
            options=dict(source_checkout="/external/pinned/source", host="127.0.0.1", port=19113),
        ),
        providers=dict(
            vla=dict(
                type="fake",
                options=dict(
                    actions=[dict(kind="joint_position", arguments=dict(values=[0.0] * 14))]
                ),
            )
        ),
    )


def test_workflow_native_factory_two_tools_and_three_feedback_images(tmp_path, monkeypatch):
    from alphaapollo.common.execution.robotics.backends import robodojo

    rpc = NativeRPC()
    monkeypatch.setattr(robodojo, "connect_robodojo", lambda **kw: rpc)
    config = options(tmp_path)
    _validate_robotics_environment_options(config)
    task = SimpleNamespace(
        task_id="tower-3",
        prompt="build the tower",
        tools=("control_arm", "vla_act"),
        metadata={},
        task_payload=dict(
            benchmark="robodojo",
            environment_version=ROBODOJO_REVISION,
            native_task="build_tower",
            initial_state_index=3,
            simulator_seed=7,
        ),
    )
    env = _robotics_environment(task, config)
    try:
        initial = env.init(
            EnvironmentContext(
                session_id="pilot",
                actor="robot",
                task_id=task.task_id,
                user_prompt=task.prompt,
                task_payload=task.task_payload,
            )
        )
        assert sum(block["type"] == "image_url" for block in initial.observation) == 3
        payload = json.loads(
            next(
                block["text"]
                for block in initial.observation
                if block["type"] == "text" and block["text"].startswith("{")
            )
        )
        assert set(payload["observation"]["proprio"]["arms"]) == {"left", "right"}
        specs = {s.tool_id: s for s in env.tool_specs()}
        assert "targets" in specs["control_arm"].parameters["required"]
        for tool, arguments in (
            (
                "control_arm",
                dict(targets=targets(), steps=1, episode_steps_used=0, reason="approach"),
            ),
            ("vla_act", dict(instruction=task.prompt, max_actions=1)),
        ):
            result = env.step(
                {
                    "tool_calls": [
                        dict(
                            id=tool,
                            type="function",
                            function=dict(name=tool, arguments=json.dumps(arguments)),
                        )
                    ]
                }
            )
            assert result.env_action_valid, result.observation
        assert rpc.tick == 2
        assert sum(op == "reset" for op, _ in rpc.calls) == 1
        execution = result.metadata["robotics_execution"]
        assert execution["turn"]["episode_steps_after"] == 2
        handlers = [
            row for row in execution["boundaries"]["occurrences"] if row["kind"] == "handler"
        ]
        assert [row["tool_id"] for row in handlers] == ["control_arm", "vla_act"]
        assert all(row["exit_code"] == 0 for row in handlers)
    finally:
        env.close()
    assert rpc.closed


def recipe(monkeypatch, tmp_path):
    values = dict(
        APOLLO_ROBODOJO_PUBLIC_TASK="/prepared/public.jsonl",
        APOLLO_ROBODOJO_PRIVATE_TASK="/prepared/private.jsonl",
        ALPHAAPOLLO_ROBOTICS_RUN_DIR=str(tmp_path),
        APOLLO_ROBODOJO_STEP_BUDGET="10",
        APOLLO_GPT_AS_POLICY_CHECKOUT="/external/pinned/source",
        APOLLO_ROBODOJO_CHECKPOINT_SHA256="a" * 64,
    )
    for key, value in values.items():
        monkeypatch.setenv(key, value)
    path = (
        Path(__file__).resolve().parents[2]
        / "examples/robotics/configs/runs/robodojo_gpt_hybrid.yaml"
    )
    raw = OmegaConf.to_container(OmegaConf.load(path), resolve=True)
    return raw


def test_shipped_recipe_preflight_and_runtime_catalog(monkeypatch, tmp_path):
    raw = recipe(monkeypatch, tmp_path)
    config = parse_run_config(raw)
    validate_composition_config(config)
    schemas = _runtime_tool_schemas(config, {}, "robot_agent")
    assert {s["function"]["name"] for s in schemas} == {"control_arm", "vla_act"}
    control = next(s["function"] for s in schemas if s["function"]["name"] == "control_arm")
    assert "targets" in control["parameters"]["required"]


@pytest.mark.parametrize(
    "field,value", [("concurrency", 2), ("samples", 2), ("limit", None), ("resume", True)]
)
def test_single_worker_cannot_be_shared_or_reused(monkeypatch, tmp_path, field, value):
    raw = recipe(monkeypatch, tmp_path)
    raw["execution"][field] = value
    with pytest.raises(ConfigError, match="fresh worker"):
        validate_composition_config(parse_run_config(raw))


@pytest.mark.parametrize("timeout", [0, -1, True, "30", float("inf"), float("nan")])
def test_policy_startup_timeout_rejected_during_preflight(tmp_path, timeout):
    config = options(tmp_path)
    config["providers"]["vla"] = dict(
        type="robodojo_openpi",
        options=dict(
            host="127.0.0.1", port=8000, checkpoint_sha256="a" * 64, startup_timeout_s=timeout
        ),
    )
    with pytest.raises(ConfigError, match="startup_timeout_s"):
        _validate_robotics_environment_options(config)


def test_provider_forwards_startup_budget_and_closes_on_identity_failure(monkeypatch):
    from alphaapollo.common.generation.vla.adapters import robodojo_openpi
    from alphaapollo.workflows._robotics.providers import _robotics_vla_provider

    budgets, closed = [], []
    policy = SimpleNamespace(
        _ws=SimpleNamespace(close=lambda: closed.append(True)),
        get_server_metadata=lambda: {},
    )

    def connect(**kwargs):
        budgets.append(kwargs["startup_timeout_s"])
        return policy

    monkeypatch.setattr(robodojo_openpi, "connect_robodojo_policy", connect)
    for extra in ({}, {"startup_timeout_s": 0.5}):
        with pytest.raises(ValueError, match="fresh identified"):
            _robotics_vla_provider(
                dict(
                    type="robodojo_openpi",
                    options=dict(
                        host="127.0.0.1",
                        port=8000,
                        checkpoint_sha256="a" * 64,
                        **extra,
                    ),
                ),
                load_artifact=lambda ref: b"",
            )
    assert budgets == [30.0, 0.5]
    assert len(closed) == 2


def test_inference_timeout_still_closes_policy_and_never_retries(monkeypatch):
    import threading

    from alphaapollo.common.execution.robotics import PublicRobotObservation
    from alphaapollo.common.execution.tools.robotics.vla import VLARequest
    from alphaapollo.common.generation.vla.adapters import robodojo_openpi
    from alphaapollo.workflows._robotics.providers import _robotics_vla_provider

    closed, finished = threading.Event(), threading.Event()
    calls = []
    policy = SimpleNamespace(_ws=SimpleNamespace(close=closed.set))

    class SlowAdapter:
        def __init__(self, **kwargs):
            pass

        def infer(self, **kwargs):
            calls.append(kwargs)
            try:
                assert closed.wait(2)
            finally:
                finished.set()

    monkeypatch.setattr(robodojo_openpi, "connect_robodojo_policy", lambda **kwargs: policy)
    monkeypatch.setattr(robodojo_openpi, "RoboDojoOpenPIAdapter", SlowAdapter)
    provider = _robotics_vla_provider(
        dict(
            type="robodojo_openpi",
            options=dict(
                host="127.0.0.1",
                port=8000,
                checkpoint_sha256="a" * 64,
            ),
        ),
        load_artifact=lambda ref: b"",
    )
    request = VLARequest("build the tower", PublicRobotObservation(), 1, timeout_s=0.05)
    try:
        with pytest.raises(TimeoutError, match="no retry"):
            provider.predict(request)
        assert closed.wait(2)
        assert finished.wait(2)
        with pytest.raises(RuntimeError, match="permanently fatal"):
            provider.predict(request)
        assert len(calls) == 1
    finally:
        provider.close()
