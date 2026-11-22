"""The default-toolset recipes compose, validate and differ only in their runtime."""

from copy import deepcopy
from pathlib import Path

import pytest

from alphaapollo.domains.robotics.tools import default_toolset
from alphaapollo.workflows.config import ConfigError, compose_config_mapping
from alphaapollo.workflows.setup.robotics.config import parse_robotics_run_config
from alphaapollo.workflows.setup.robotics.methods import _validate_agent_method_options
from alphaapollo.workflows.setup.robotics.resources import validate_composition_config
from tests.integration.workflows.test_robodojo_evaluation import prepared as prepared

RUNS = Path("examples/robotics/configs/runs")
NAMES = ("robodojo_default_toolset_v0.yaml", "robodojo_default_toolset_v0_gpt.yaml")
AGY = "robodojo_default_toolset_v0_agy.yaml"


def _compose(monkeypatch, tmp_path, name):
    audit = tmp_path / "audit"
    audit.mkdir(mode=0o700, exist_ok=True)
    monkeypatch.setenv("ALPHAAPOLLO_PI_AUDIT_DIR", str(audit))
    raw = compose_config_mapping(RUNS / name)
    config = parse_robotics_run_config(raw)
    validate_composition_config(config)
    return raw, config


@pytest.mark.parametrize("name", (*NAMES, AGY))
def test_recipe_grants_the_seven_tools_and_owned_prompt(prepared, monkeypatch, tmp_path, name):
    raw, config = _compose(monkeypatch, tmp_path, name)
    assert raw["runtimes"]["robot_agent"]["options"]["tools"] == list(default_toolset.TOOL_IDS)
    assert "system_prompt" not in raw["driver"]["options"]
    assert raw["environment"]["options"]["backend"]["options"]["enable_calibration"] is True
    assert not raw["environment"]["options"]["backend"]["options"].get("enable_depth")
    assert raw.get("deployment") is None and raw.get("policy") is None
    assert raw["evaluation_profile"]["episode_timeout_s"] == 6000
    spec = _validate_agent_method_options(config)
    assert spec.toolset == default_toolset.TOOLSET_ID
    assert spec.system_prompt == default_toolset.SYSTEM_PROMPT
    assert spec.capabilities.tool_ids == default_toolset.TOOL_IDS


def test_gpt_and_qwen_recipes_differ_only_in_runtime(prepared, monkeypatch, tmp_path):
    qwen, gpt = (deepcopy(_compose(monkeypatch, tmp_path, name)[0]) for name in NAMES)
    for raw in (qwen, gpt):
        raw["execution"].pop("run_id")
        raw["runtimes"].pop("robot_agent")
    assert qwen == gpt


def test_agy_recipe_differs_from_qwen_only_in_runtime(prepared, monkeypatch, tmp_path):
    qwen, agy = (deepcopy(_compose(monkeypatch, tmp_path, name)[0]) for name in (NAMES[0], AGY))
    options = agy["runtimes"]["robot_agent"]["options"]
    assert options["agent"] == "agy"
    assert options["tools"] == list(default_toolset.TOOL_IDS)
    assert options["session"]["proxy"] is None
    assert options["session"]["memory_max"] == "3G"
    for raw in (qwen, agy):
        raw["execution"].pop("run_id")
        raw["runtimes"].pop("robot_agent")
    assert qwen == agy


def test_toolset_refuses_a_second_prompt_and_simulator_depth(prepared, monkeypatch, tmp_path):
    raw, _ = _compose(monkeypatch, tmp_path, NAMES[0])
    with_prompt = deepcopy(raw)
    with_prompt["driver"]["options"]["system_prompt"] = "x"
    with pytest.raises(ConfigError, match="system_prompt"):
        _validate_agent_method_options(parse_robotics_run_config(with_prompt))
    with_depth = deepcopy(raw)
    with_depth["environment"]["options"]["backend"]["options"]["enable_depth"] = True
    with pytest.raises(ConfigError, match="depth"):
        _validate_agent_method_options(parse_robotics_run_config(with_depth))


def test_toolset_refuses_cross_episode_memory(prepared, monkeypatch, tmp_path):
    raw, _ = _compose(monkeypatch, tmp_path, NAMES[0])
    raw = deepcopy(raw)
    raw["memory"] = {"mode": "working", "adapter": "robotics", "profile": "full"}
    with pytest.raises(ConfigError, match="remove cross-episode memory"):
        _validate_agent_method_options(parse_robotics_run_config(raw))


def test_a_null_toolset_still_requires_a_system_prompt(prepared, monkeypatch, tmp_path):
    raw, _ = _compose(monkeypatch, tmp_path, NAMES[0])
    raw = deepcopy(raw)
    raw["driver"]["options"]["toolset"] = None
    with pytest.raises(ConfigError, match=r"missing required keys: \['system_prompt'\]"):
        _validate_agent_method_options(parse_robotics_run_config(raw))


def test_vla_free_agent_composes_without_a_policy_service(prepared, monkeypatch):
    import alphaapollo.workflows.setup.runtime as runtime_resources
    from alphaapollo.workflows.setup.robotics.resources import compose_robotics_evaluation_resources

    raw = deepcopy(prepared.raw)
    raw["deployment"] = None
    raw["environment"]["options"]["backend"]["options"]["enable_calibration"] = True
    raw["driver"] = {
        "type": "agent",
        "options": {"runtime": "robot_agent", "toolset": default_toolset.TOOLSET_ID},
    }
    raw["runtimes"] = {
        "robot_agent": {
            "type": "alphaapollo",
            "options": {
                "backend": {"type": "fake", "options": {}},
                "model": "fixture-model",
                "tools": list(default_toolset.TOOL_IDS),
            },
        }
    }
    published = []
    build = runtime_resources._build_runtime

    def capture(spec, **kwargs):
        published.append(kwargs["tools"])
        return build(spec, **kwargs)

    monkeypatch.setattr(runtime_resources, "_build_runtime", capture)
    with compose_robotics_evaluation_resources(parse_robotics_run_config(raw)) as resources:
        names = [tool["function"]["name"] for tool in published[0]]
        assert names == list(default_toolset.TOOL_IDS)
        descriptions = {t["function"]["name"]: t["function"]["description"] for t in published[0]}
        assert descriptions["move"] == default_toolset.MOVE_DESCRIPTION
        assert descriptions["finish"] == default_toolset.FINISH_DESCRIPTION
        from alphaapollo.domains.robotics.policy.serving.robodojo import NoRoboDojoPolicy
        from alphaapollo.domains.robotics.runtime.backends.robodojo.session import (
            ManagedRoboDojoBackend,
        )

        backend = resources.activate_backend()
        assert isinstance(backend, ManagedRoboDojoBackend)
        assert isinstance(backend.policy, NoRoboDojoPolicy)
        assert resources.deployment_identity["type"] == "task_worker_no_policy"

    raw["runtimes"]["robot_agent"]["options"]["tools"].append("vla_act")
    with pytest.raises(ConfigError):
        validate_composition_config(parse_robotics_run_config(raw))


@pytest.mark.parametrize(
    "name",
    (
        "robodojo_default_toolset_v0_single_view.yaml",
        "robodojo_default_toolset_v0_single_view_gpt.yaml",
    ),
)
def test_single_view_ablation_adds_only_the_locate_service(prepared, monkeypatch, tmp_path, name):
    monkeypatch.setenv("ALPHAAPOLLO_LOCATE_SERVICE_URL", "http://127.0.0.1:18990")
    raw, config = _compose(monkeypatch, tmp_path, name)
    base, _ = _compose(monkeypatch, tmp_path, name.replace("_single_view", ""))
    assert not raw["environment"]["options"]["backend"]["options"].get("enable_depth")
    spec = _validate_agent_method_options(config)
    assert spec.toolset == default_toolset.TOOLSET_SINGLE_VIEW_ID
    assert spec.locate_service == "http://127.0.0.1:18990"
    assert spec.system_prompt == default_toolset.SYSTEM_PROMPT
    locate = default_toolset.SPECS_BY_TOOLSET[spec.toolset]["locate"]
    assert locate.parameters["properties"]["points"]["minItems"] == 1
    trimmed = [deepcopy(x) for x in (raw, base)]
    for side in trimmed:
        side["execution"].pop("run_id")
        side["driver"]["options"].pop("locate_service", None)
        side["driver"]["options"].pop("toolset")
    assert trimmed[0] == trimmed[1]
    missing = deepcopy(raw)
    missing["driver"]["options"].pop("locate_service")
    with pytest.raises(ConfigError, match="locate_service"):
        _validate_agent_method_options(parse_robotics_run_config(missing))
    extra = deepcopy(base)
    extra["driver"]["options"]["locate_service"] = "http://127.0.0.1:1"
    with pytest.raises(ConfigError, match="locate_service"):
        _validate_agent_method_options(parse_robotics_run_config(extra))
    # The variant is about locate: without it the run would be the base toolset under
    # the single-view identity.
    unlocated = deepcopy(raw)
    unlocated["runtimes"]["robot_agent"]["options"]["tools"].remove("locate")
    with pytest.raises(ConfigError, match="needs the tools \\['locate'\\]"):
        _validate_agent_method_options(parse_robotics_run_config(unlocated))


@pytest.mark.parametrize(
    "name",
    (
        "robodojo_default_toolset_v0_pick_place.yaml",
        "robodojo_default_toolset_v0_pick_place_gpt.yaml",
    ),
)
def test_pick_place_ablation_adds_one_tool_and_one_prompt_line(
    prepared, monkeypatch, tmp_path, name
):
    raw, config = _compose(monkeypatch, tmp_path, name)
    base, _ = _compose(monkeypatch, tmp_path, name.replace("_pick_place", ""))
    spec = _validate_agent_method_options(config)
    assert spec.toolset == default_toolset.TOOLSET_PICK_PLACE_ID
    assert "pick_and_place" in spec.capabilities.tool_ids
    assert spec.system_prompt != default_toolset.SYSTEM_PROMPT
    assert (
        spec.system_prompt.replace(
            "pick_and_place runs steps 1 to 6 in one call for an ordinary pick-and-place; use\n"
            "move, grasp and release yourself when it fails or the motion is different.\n",
            "",
        )
        == default_toolset.SYSTEM_PROMPT
    )
    trimmed = [deepcopy(x) for x in (raw, base)]
    for side in trimmed:
        side["execution"].pop("run_id")
        side["driver"]["options"].pop("toolset")
        side["runtimes"]["robot_agent"]["options"].pop("tools")
    assert trimmed[0] == trimmed[1]
    # The added prompt line names pick_and_place, so the grant must contain it.
    ungranted = deepcopy(raw)
    ungranted["runtimes"]["robot_agent"]["options"]["tools"].remove("pick_and_place")
    with pytest.raises(ConfigError, match="needs the tools \\['pick_and_place'\\]"):
        _validate_agent_method_options(parse_robotics_run_config(ungranted))


def test_workspace_ablation_adds_only_the_workspace(prepared, monkeypatch, tmp_path):
    from alphaapollo.workflows.setup.robotics import methods

    # The Pi package itself is checked on the host that runs the episodes.
    monkeypatch.setattr(methods, "PiFileTools", lambda node, package: None)
    package = tmp_path / "pi-coding-agent"
    package.mkdir()
    monkeypatch.setenv("ALPHAAPOLLO_WORKSPACE_IMAGE", "sha256:" + "a" * 64)
    monkeypatch.setenv("ALPHAAPOLLO_WORKSPACE_NODE", "/usr/bin/node")
    monkeypatch.setenv("ALPHAAPOLLO_WORKSPACE_PI_PACKAGE", str(package))
    monkeypatch.setenv("ALPHAAPOLLO_ROBOTICS_RUN_DIR", str(tmp_path / "run"))
    raw, config = _compose(monkeypatch, tmp_path, "robodojo_default_toolset_v0_workspace.yaml")
    base, _ = _compose(monkeypatch, tmp_path, "robodojo_default_toolset_v0.yaml")
    spec = _validate_agent_method_options(config)
    assert spec.toolset == default_toolset.TOOLSET_ID
    assert spec.system_prompt == default_toolset.SYSTEM_PROMPT
    assert spec.capabilities.tool_ids == default_toolset.TOOL_IDS
    assert spec.capabilities.workspace_tool_ids == ("read", "ls", "grep", "find", "write")
    workspace = raw["driver"]["options"]["workspace"]
    assert workspace["file_tools"] == "pi"
    # The largest allowed limit: a slow container start must not cost the episode.
    assert workspace["timeout_s"] == 30
    assert all(workspace["memory_aids"].values()) and len(workspace["memory_aids"]) == 4
    trimmed = [deepcopy(x) for x in (raw, base)]
    for side in trimmed:
        side["execution"].pop("run_id")
        side["driver"]["options"].pop("workspace", None)
        side["runtimes"]["robot_agent"]["options"].pop("tools")
    assert trimmed[0] == trimmed[1]
