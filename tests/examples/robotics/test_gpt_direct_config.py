"""The runnable GPT preset composes without acquiring a VLA service."""

from pathlib import Path

import pytest

from alphaapollo.workflows.config import ConfigError, compose_config_mapping, parse_run_config
from alphaapollo.workflows.resources import (
    compose_robotics_evaluation_resources,
    validate_composition_config,
)
from tests.examples.robotics.test_robotics_evaluation_runs import (
    robotics_run_environment as robotics_run_environment,
)


@pytest.fixture
def direct_mapping(robotics_run_environment):
    return compose_config_mapping(
        Path("examples/robotics/configs/runs/liberopro_gpt_direct.yaml"),
    )


def test_gpt_preset_has_no_vla_and_preserves_requested_budget(direct_mapping, monkeypatch):
    config = parse_run_config(direct_mapping)
    validate_composition_config(config)
    assert config.deployment is None
    assert config.driver.options["image_frame"] == "libero_policy"
    assert config.evaluation_profile.rollouts_per_task == 10
    assert all(s.policy_horizon == 2000 for s in config.evaluation_profile.suites)
    assert config.runtimes["robot_agent"].options["tools"] == ("control_arm",)
    session = config.runtimes["robot_agent"].options["session"]
    assert session["sandbox"] == "workspace-write"
    assert session["reasoning_effort"] == "low"
    assert config.runtimes["robot_agent"].options["agent"] == "codex_app_server"

    import alphaapollo.workflows._robotics.backends as backends
    import alphaapollo.workflows._robotics.deployment as deployment
    import alphaapollo.workflows._robotics.methods as methods

    def build(*args, adapter, **kwargs):
        assert adapter is None
        return object(), {"driver": "agent"}

    def forbidden(*args, **kwargs):
        pytest.fail("pure GPT composition must not acquire an OpenPI service")

    monkeypatch.setattr(methods, "_build_evaluation_method", build)
    monkeypatch.setattr(deployment, "_start_managed_openpi", forbidden)

    def build_backend(*args, native_horizon, **kwargs):
        assert native_horizon == 2011
        return object()

    monkeypatch.setattr(backends, "_libero_robot_backend", build_backend)
    resources = compose_robotics_evaluation_resources(config)
    try:
        assert resources.adapter_identity == {"type": "none"}
        assert resources.deployment_identity == {"type": "none"}
        assert not resources.checkpoint_identity_verified
        assert resources.backend_identity["native_horizon"] == 2011
        resources.activate_backend()
    finally:
        resources.close()


def test_vla_tool_without_deployment_fails_before_acquisition(direct_mapping):
    direct_mapping["driver"]["options"]["image_frame"] = "upright"
    direct_mapping["runtimes"]["robot_agent"]["options"]["tools"] = ["vla_act"]
    with pytest.raises(ConfigError, match="vla_act requires deployment"):
        validate_composition_config(parse_run_config(direct_mapping))


@pytest.mark.parametrize(
    ("tools", "message"),
    [
        (["control_arm", "segment"], "requires driver.options.perception"),
        (["vla_act"], "vla_act requires deployment"),
    ],
)
def test_tools_require_their_provider_in_policy_frame(direct_mapping, tools, message):
    direct_mapping["driver"]["options"]["image_frame"] = "upright"
    direct_mapping["runtimes"]["robot_agent"]["options"]["tools"] = tools
    with pytest.raises(ConfigError, match=message):
        validate_composition_config(parse_run_config(direct_mapping))


def test_policy_frame_rejects_pixel_tools_until_their_frames_are_adapted(direct_mapping):
    direct_mapping["runtimes"]["robot_agent"]["options"]["tools"] = [
        "control_arm",
        "inspect_image",
        "review_history",
        "view_env_state",
    ]
    with pytest.raises(ConfigError, match="pixel-based tools require"):
        validate_composition_config(parse_run_config(direct_mapping))


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        (("session", "model"), "another-model", "must match"),
        (("session", "tools"), ["control_arm"], "options.session.tools"),
        (("reuse_workspace",), True, "fresh workspace"),
        (("session", "mcp_servers"), {}, "mcp_servers"),
    ],
)
def test_app_server_conflicting_configuration_fails_before_acquisition(
    direct_mapping, path, value, message
):
    options = direct_mapping["runtimes"]["robot_agent"]["options"]
    target = options
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    with pytest.raises(ConfigError, match=message):
        validate_composition_config(parse_run_config(direct_mapping))


@pytest.mark.parametrize("image_frame", [None, "upright", "libero_policy"])
def test_direct_identity_records_prompt_role_and_explicit_policy_mode(
    direct_mapping, image_frame, monkeypatch
):
    import alphaapollo.workflows._robotics.deployment as deployment

    def forbidden(*args, **kwargs):
        pytest.fail("pure GPT composition must not acquire an OpenPI service")

    monkeypatch.setattr(deployment, "_start_managed_openpi", forbidden)
    if image_frame is None:
        direct_mapping["driver"]["options"].pop("image_frame")
    else:
        direct_mapping["driver"]["options"]["image_frame"] = image_frame
    config = parse_run_config(direct_mapping)
    # Exercise the public composer and its no-deployment builder call together.
    with compose_robotics_evaluation_resources(config) as resources:
        identity = resources.method
        runner = resources.evaluation_method._runner
        assert runner._image_frame == (image_frame or "upright")
        assert runner._gpt6_review is False
        assert ("image_frame" in identity) == (image_frame is not None)
        if image_frame is not None:
            assert identity["image_frame"] == image_frame
        assert identity["policy_mode"] == "gpt_direct"
        assert identity["tools"] == ["control_arm"]
        assert identity["max_vla_actions"] is None
        assert identity["sampling"]["reasoning"] == "low"
        backend = identity["generation_backend"]
        assert backend["agent"] == "codex_app_server"
        assert backend["config"]["prompt_role"] == "developer"
        assert backend["config"]["observation_history"] == "episode_files_v1"
