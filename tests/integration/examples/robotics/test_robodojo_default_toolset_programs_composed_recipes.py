"""Composed P1 recipes: programs x {vla, single_view, single_view_vla} on GPT."""

from pathlib import Path

import pytest
import yaml

from alphaapollo.domains.robotics.tools import default_toolset
from alphaapollo.workflows.setup.robotics._methods import workspace as method_workspace
from alphaapollo.workflows.setup.robotics.config import parse_robotics_run_config
from alphaapollo.workflows.setup.robotics.resources import validate_composition_config
from tests.integration.examples.robotics.test_robodojo_default_toolset_recipes import (
    V1_GRANT,
    _compose_v1,
    _validate,
)
from tests.integration.examples.robotics.test_robodojo_default_toolset_recipes import (
    integrated as integrated,
)
from tests.integration.workflows.test_robodojo_evaluation import prepared as prepared

RUNS_DIR = Path(__file__).resolve().parents[4] / "examples/robotics/configs/runs"

COMPOSED_RECIPES = tuple(
    recipe
    for recipe in (
        (
            "robodojo_default_toolset_programs_vla_gpt.yaml",
            default_toolset.TOOLSET_V1_2_4_PROGRAMS_VLA_ID,
            True,
            False,
        ),
        (
            "robodojo_default_toolset_programs_single_view_gpt.yaml",
            default_toolset.TOOLSET_V1_2_4_PROGRAMS_SINGLE_VIEW_ID,
            False,
            True,
        ),
        (
            "robodojo_default_toolset_programs_single_view_vla_gpt.yaml",
            default_toolset.TOOLSET_V1_2_4_PROGRAMS_SINGLE_VIEW_VLA_ID,
            True,
            True,
        ),
    )
    # Some recipes are not part of every distribution.
    if (RUNS_DIR / recipe[0]).is_file()
)


@pytest.mark.parametrize(("name", "toolset", "has_vla", "has_sv"), COMPOSED_RECIPES)
def test_composed_recipes_explicitly_pin_toolset_and_relay_limit_and_validate(
    prepared, monkeypatch, tmp_path, integrated, name, toolset, has_vla, has_sv
):
    from alphaapollo.workflows.setup.robotics import methods

    raw_yaml = yaml.safe_load((RUNS_DIR / name).read_text(encoding="utf-8"))
    assert raw_yaml["driver"]["options"]["toolset"] == toolset
    assert raw_yaml["driver"]["options"]["workspace"]["robot_cli"]["max_actions_per_call"] == 32
    assert "robodojo_default_toolset_gpt" not in raw_yaml["defaults"]

    if has_vla:
        monkeypatch.setenv("APOLLO_ROBODOJO_CHECKPOINT_SHA256", "d" * 64)
    raw = _compose_v1(monkeypatch, tmp_path, name)
    config = parse_robotics_run_config(raw)
    validate_composition_config(config)
    spec = _validate(raw)
    assert spec.toolset == toolset
    assert spec.system_prompt == default_toolset.system_prompt(toolset)
    assert default_toolset.is_system_prompt(spec.toolset, spec.system_prompt)
    assert spec.workspace["robot_cli"]["max_actions_per_call"] == 32
    assert spec.workspace["robot_cli"]["stop_after_failure"] is True

    expected_grant = (
        (*default_toolset.TOOL_IDS[:-1], "vla_act", "finish", *default_toolset.GENERAL_TOOL_IDS)
        if has_vla
        else tuple(V1_GRANT)
    )
    assert spec.capabilities.runtime_tool_ids == expected_grant
    assert (spec.locate_service is not None) is has_sv
    assert (config.deployment is not None) is has_vla

    monkeypatch.setattr(
        method_workspace, "workspace_interface_sha256", lambda *args, **kwargs: kwargs
    )
    identity = methods._agent_method_identity(
        config,
        spec=spec,
        pi_configured_default=False,
        pi_runner_version=None,
        locate_service_identity={"model": "moge2", "version": "1"} if has_sv else None,
        vla_service_identity=(
            {"checkpoint_sha256": "d" * 64, "config": "pi05_arx", "implementation": "shared"}
            if has_vla
            else None
        ),
    )
    assert identity["toolset"] == default_toolset.toolset_identity(toolset)
    assert identity["toolset"]["version"] == "v1.2.4"
