"""The gripwatch experiment recipe: the GPT default with only the toolset changed."""

from alphaapollo.domains.robotics.tools import default_toolset
from alphaapollo.workflows.setup.robotics.config import parse_robotics_run_config
from alphaapollo.workflows.setup.robotics.resources import validate_composition_config
from tests.integration.examples.robotics.test_robodojo_default_toolset_recipes import (
    V1_GRANT,
    _changed,
    _compose_v1,
    _validate,
)
from tests.integration.examples.robotics.test_robodojo_default_toolset_recipes import (
    integrated as integrated,
)
from tests.integration.workflows.test_robodojo_evaluation import prepared as prepared

GRIPWATCH = default_toolset.TOOLSET_V1_2_4_GRIPWATCH_ID


def test_gripwatch_recipe_is_lean_v1_2_4_gpt_with_only_the_toolset_changed(
    prepared, monkeypatch, tmp_path, integrated
):
    from alphaapollo.workflows.setup.robotics import methods

    base = _compose_v1(monkeypatch, tmp_path, "robodojo_default_toolset_v1_2_4_lean_gpt.yaml")
    raw = _compose_v1(monkeypatch, tmp_path, "robodojo_default_toolset_gripwatch_gpt.yaml")
    assert _changed(base, raw) == {"execution.run_id", "driver.options.toolset"}
    assert base["driver"]["options"]["toolset"] == default_toolset.TOOLSET_V1_2_4_ID
    config = parse_robotics_run_config(raw)
    validate_composition_config(config)
    spec = _validate(raw)
    assert spec.toolset == GRIPWATCH
    assert spec.capabilities.runtime_tool_ids == tuple(V1_GRANT)
    assert spec.capabilities.workspace_tool_ids == default_toolset.GENERAL_TOOL_IDS
    assert spec.system_prompt == default_toolset.build_system_prompt_v1_2_4_gripwatch()
    assert default_toolset.is_system_prompt(spec.toolset, spec.system_prompt)
    monkeypatch.setattr(methods, "workspace_interface_sha256", lambda *args, **kwargs: kwargs)
    identity = methods._agent_method_identity(
        config, spec=spec, pi_configured_default=False, pi_runner_version=None
    )
    assert identity["toolset"] == default_toolset.toolset_identity(GRIPWATCH)
    assert identity["toolset"]["version"] == "v1.2.4"
