from __future__ import annotations

from importlib import resources

import pytest

from alphaapollo.common.prompts import (
    PromptConfigError,
    PromptSpec,
    prompt_digest,
    resolve_prompt,
)

_CONSUMER_VARIABLES = (
    ("roles.model_default", "user_template", "render_user", {"problem"}),
    ("roles.problem_analyst", "user_template", "render_user", {"problem"}),
    ("roles.proposer", "user_template", "render_user", {"problem", "candidate"}),
    ("roles.ensemble_proposer", "user_template", "render_user", {"problem", "candidate"}),
    ("roles.verifier", "user_template", "render_user", {"request_id", "problem", "candidate"}),
    ("roles.reviser", "user_template", "render_user", {"problem", "candidate", "feedback"}),
    (
        "roles.ensemble_reviser",
        "user_template",
        "render_user",
        {"problem", "candidate", "feedback"},
    ),
    ("roles.finalizer", "user_template", "render_user", {"problem", "candidate", "feedback"}),
    (
        "roles.ensemble_finalizer",
        "user_template",
        "render_user",
        {"problem", "candidate", "feedback"},
    ),
    (
        "environments.alfworld",
        "user_template",
        "render_user",
        {"current_observation", "admissible_actions"},
    ),
    (
        "environments.alfworld",
        "continuation_template",
        "render_continuation",
        {
            "task_description",
            "step_count",
            "history_length",
            "action_history",
            "current_observation",
            "admissible_actions",
        },
    ),
    ("environments.search", "user_template", "render_user", {"task_description"}),
    (
        "environments.search",
        "continuation_template",
        "render_continuation",
        {"task_description", "step_count", "memory_context"},
    ),
    (
        "environments.sokoban",
        "user_template",
        "render_user",
        {"current_observation"},
    ),
    (
        "environments.sokoban",
        "continuation_template",
        "render_continuation",
        {
            "step_count",
            "history_length",
            "action_history",
            "current_step",
            "current_observation",
        },
    ),
    ("environments.sokoban", "visual_template", "render_visual", set()),
    (
        "environments.webshop",
        "user_template",
        "render_user",
        {"task_description", "current_observation", "available_actions"},
    ),
    (
        "environments.webshop",
        "continuation_template",
        "render_continuation",
        {
            "task_description",
            "step_count",
            "history_length",
            "action_history",
            "current_observation",
            "available_actions",
        },
    ),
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


@pytest.mark.parametrize(("prompt_ref", "template", "renderer", "variables"), _CONSUMER_VARIABLES)
def test_builtin_prompt_variants_match_their_consumer_variables(
    prompt_ref: str,
    template: str,
    renderer: str,
    variables: set[str],
) -> None:
    prompt = resolve_prompt(prompt_ref)

    assert prompt.variables[template] == variables
    assert isinstance(getattr(prompt, renderer)(**dict.fromkeys(variables, "value")), str)


def test_every_packaged_prompt_has_a_consumer_variable_contract() -> None:
    root = resources.files("alphaapollo.common.prompts.resources")
    packaged = {
        f"{category.name}.{resource.name.removesuffix('.yaml')}"
        for category in root.iterdir()
        if category.is_dir() and not category.name.startswith("__")
        for resource in category.iterdir()
        if resource.name.endswith(".yaml")
    }

    assert packaged == {case[0] for case in _CONSUMER_VARIABLES}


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
