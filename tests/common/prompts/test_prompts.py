from __future__ import annotations

import pytest

from alphaapollo.common.prompts import (
    PromptConfigError,
    PromptSpec,
    prompt_digest,
    resolve_prompt,
)


def test_resolver_returns_one_cached_immutable_resource() -> None:
    first = resolve_prompt("roles.proposer")
    second = resolve_prompt("roles.proposer")

    assert first is second
    assert first.prompt_ref == "roles.proposer"
    assert first.version == 1
    assert first.variables["user_template"] == {"problem", "candidate"}

    with pytest.raises(TypeError):
        first.variables["user_template"] = frozenset()  # type: ignore[index]


def test_model_default_omits_the_system_message() -> None:
    prompt = resolve_prompt("roles.model_default")

    assert prompt.render_messages(problem="2 + 2") == ({"role": "user", "content": "2 + 2"},)
    assert prompt.digest(problem="2 + 2") == prompt_digest("", "2 + 2")


def test_environment_resource_renders_each_declared_variant() -> None:
    prompt = resolve_prompt("environments.sokoban")

    assert "Current observation:\nboard" in prompt.render_user(current_observation="board")
    assert "Step 2 observation" in prompt.render_continuation(
        step_count=1,
        history_length=1,
        action_history="Up",
        current_step=2,
        current_observation="board",
    )
    assert "<image>" in prompt.render_visual()


@pytest.mark.parametrize(
    "variables, match",
    [
        ({"problem": "p"}, "missing"),
        ({"problem": "p", "candidate": "c", "extra": "x"}, "unexpected"),
    ],
)
def test_render_rejects_variable_drift(variables: dict[str, str], match: str) -> None:
    with pytest.raises(PromptConfigError, match=match):
        resolve_prompt("roles.proposer").render_user(**variables)


def test_prompt_mapping_is_strict() -> None:
    with pytest.raises(PromptConfigError, match="unknown keys"):
        PromptSpec.from_mapping("roles.bad", {"version": 1, "extends": "roles.proposer"})

    with pytest.raises(PromptConfigError, match="invalid placeholder"):
        PromptSpec.from_mapping(
            "roles.bad",
            {"version": 1, "user_template": "{problem.__class__}"},
        )


@pytest.mark.parametrize(
    "prompt_ref",
    ["missing.prompt", "roles/solver", "Roles.solver", []],
)
def test_resolver_rejects_unknown_or_malformed_references(prompt_ref: object) -> None:
    with pytest.raises(PromptConfigError):
        resolve_prompt(prompt_ref)  # type: ignore[arg-type]
