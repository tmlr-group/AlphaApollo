"""GPT Direct composition cannot replace another method's prompt or tool grants."""

from copy import deepcopy
from pathlib import Path

import pytest

from alphaapollo.reasoning.runtime import AgentRuntime
from alphaapollo.workflows._robotics import methods
from alphaapollo.workflows.config import compose_config_mapping, parse_run_config
from alphaapollo.workflows.resources import validate_composition_config
from tests.examples.robotics.test_robotics_evaluation_runs import (
    robotics_run_environment as robotics_run_environment,
)

RUN_CONFIGS = Path("examples/robotics/configs/runs")


class _UnstartedRuntime(AgentRuntime):
    def run_batch(self, tasks):
        pytest.fail("composition must not run an Agent or acquire a model")


class _UnstartedVLA:
    def infer(self, *, observation, prompt):
        pytest.fail("composition must not perform VLA inference")

    def quarantine(self, error):
        pytest.fail("composition must not quarantine a VLA")


@pytest.mark.parametrize(
    "normal_filename",
    [
        "libero_openpi_pi05_agentic.yaml",
        "libero_openpi_pi05_pi_agentic.yaml",
        "libero_openpi_pi05_pi_configured_default.yaml",
    ],
)
def test_gpt_direct_does_not_change_agent_vla_composition(
    robotics_run_environment, monkeypatch, normal_filename
):
    """Exercise the shared method builder in normal -> Direct -> normal order."""
    import alphaapollo.reasoning.robotics as robotics

    monkeypatch.setenv("ALPHAAPOLLO_PI_PROVIDER", "deepseek")
    monkeypatch.setenv("ALPHAAPOLLO_AGENT_MODEL", "deepseek-model")
    runner_arguments = []
    runtime_arguments = []
    original_runner = robotics.RuntimeAgentEpisodeRunner

    def capture_runner(**kwargs):
        runner_arguments.append(kwargs)
        return original_runner(**kwargs)

    def build_runtime(name, resource, **kwargs):
        runtime_arguments.append((name, resource, kwargs))
        return _UnstartedRuntime(), None

    monkeypatch.setattr(robotics, "RuntimeAgentEpisodeRunner", capture_runner)
    monkeypatch.setattr(methods.runtime_resources, "_build_runtime", build_runtime)

    def compose(filename):
        mapping = compose_config_mapping(RUN_CONFIGS / filename)
        config = parse_run_config(mapping)
        validate_composition_config(config)
        return mapping, config

    def build(config):
        runtime_options = config.runtimes["robot_agent"].options
        configured_default = runtime_options.get("session", {}).get("configured_default", False)
        return methods._build_agent_method(
            config,
            spec=methods._validate_agent_method_options(config),
            root=None,
            adapter=None if config.deployment is None else _UnstartedVLA(),
            load_artifact=lambda reference: pytest.fail("composition must not load observations"),
            owned=[],
            pi_configured_default=configured_default,
            pi_runner_version="test-pi-version" if configured_default else None,
        )[1]

    before_mapping, before = compose(normal_filename)
    before_snapshot = deepcopy(before_mapping)
    before_identity = build(before)

    _, direct = compose("liberopro_gpt_direct.yaml")
    direct_identity = build(direct)

    after_mapping, after = compose(normal_filename)
    after_identity = build(after)

    assert before_mapping == before_snapshot == after_mapping
    assert before == after
    assert before_identity == after_identity
    assert before.deployment is not None
    assert direct.deployment is None
    assert "policy_mode" not in before_identity
    assert direct_identity["policy_mode"] == "gpt_direct"

    normal_prompt = before.driver.options["system_prompt"]
    direct_prompt = direct.driver.options["system_prompt"]
    assert direct_prompt != normal_prompt
    assert [arguments["system_prompt"] for arguments in runner_arguments] == [
        normal_prompt,
        direct_prompt,
        normal_prompt,
    ]
    assert [arguments["tool_ids"] for arguments in runner_arguments] == [
        ("vla_act", "finish"),
        ("control_arm",),
        ("vla_act", "finish"),
    ]
    assert [arguments["image_frame"] for arguments in runner_arguments] == [
        "upright",
        "libero_policy",
        "upright",
    ]
    assert runtime_arguments[0][1] == runtime_arguments[2][1]
    assert runtime_arguments[0][2]["tools"] == runtime_arguments[2][2]["tools"]
    assert runtime_arguments[1][1].options["agent"] == "codex_app_server"
    assert runtime_arguments[1][1].options["session"]["reasoning_effort"] == "low"
    assert [tool["function"]["name"] for tool in runtime_arguments[1][2]["tools"]] == [
        "control_arm"
    ]
    normal_options = runtime_arguments[0][1].options
    assert "reasoning_effort" not in normal_options.get("session", {})
    if normal_options.get("agent") == "pi":
        assert normal_options["session"]["image_history_messages"] == 2
