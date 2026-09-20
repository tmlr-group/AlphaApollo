"""C2 uses the shared prompt contract without changing runtime defaults."""

from __future__ import annotations

import hashlib

import pytest

from alphaapollo.common.prompts import resolve_prompt
from alphaapollo.workflows.config import ConfigError, parse_workflow_config


def workflow_role(**extra):
    return {
        "version": 1,
        "name": "c2-explicit-selection",
        "roles": [{"id": "executor", "target": "robot_agent", **extra}],
        "steps": [{"id": "execute", "kind": "agent", "role": "executor", "output": True}],
        "entry_step": "execute",
        "transitions": [],
    }


def test_c2_resolves_through_workflow_role_without_granting_tools():
    prompt = resolve_prompt("roles.robotics_c2")
    config = parse_workflow_config(workflow_role(prompt_ref="roles.robotics_c2"))
    role = config.roles[0]

    assert role.system_prompt == prompt.system
    assert role.input_template == "{problem}"
    assert role.tools == ()
    assert prompt.render_user(problem="Put the mug on the left plate.") == (
        "Put the mug on the left plate."
    )


@pytest.mark.parametrize("field", ["system_prompt", "input_template"])
def test_c2_rejects_conflicting_inline_prompt(field):
    with pytest.raises(ConfigError, match="cannot combine prompt_ref"):
        parse_workflow_config(
            workflow_role(prompt_ref="roles.robotics_c2", **{field: "conflicting prompt"})
        )


def test_c2_preserves_the_historical_policy_revision():
    # Pins the reviewed experimental artifact, not a claim of runtime enforcement.
    prompt = resolve_prompt("roles.robotics_c2")
    assert prompt.version == 1
    assert (
        hashlib.sha256(prompt.system.encode()).hexdigest()
        == "8a553dd7835427d760931f2e67cc7a5fe2412d44f61e87d62dd0a49ebf4a8575"
    )
