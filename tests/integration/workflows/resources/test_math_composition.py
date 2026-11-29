"""Math-owned mutation composition contracts."""

from types import SimpleNamespace

import pytest

from alphaapollo.tool_execution.environments.base import EnvironmentContext, EnvironmentTransition
from alphaapollo.workflows.setup.math import resources as math_resources


class _EvaluatingEnvironment:
    def __init__(self):
        self.actions = []

    def step(self, action):
        self.actions.append(action)
        return EnvironmentTransition(
            observation="evaluated",
            reward=1.0,
            done=True,
            success=True,
            response_format_valid=True,
            env_action_valid=True,
            termination_reason="success",
            metadata={},
            executed_action=action,
        )


def test_math_diff_environment_scopes_program_format_to_the_evaluator() -> None:
    from alphaapollo.domains.math.circle_packing import CirclePackingEnvironment

    context = EnvironmentContext(
        session_id="math-format",
        actor="solver",
        user_prompt="Improve the selected parent using SEARCH/REPLACE blocks.",
    )
    standalone = CirclePackingEnvironment()
    wrapped = math_resources._MathDiffEnvironment(
        CirclePackingEnvironment(),
        {
            "parent_solution": "def run_packing(): return [], [], 0",
            "parent_program_id": "parent-1",
            "max_solution_length": 60_000,
        },
    )
    try:
        original = standalone.init(context)
        mutation = wrapped.init(context)
        # Preserve the benchmark requirements while making the agent/evaluator
        # output boundary explicit. A full program is not a valid Math response.
        assert original.observation in mutation.observation
        assert mutation.metadata == original.metadata
        assert mutation.raw_observation == original.raw_observation
        assert "<canonical_evaluator_contract>" in mutation.observation
        response_rule = mutation.observation.split("</canonical_evaluator_contract>", 1)[1]
        assert "Return only SEARCH/REPLACE blocks" in response_rule
        assert "AlphaApollo applies your blocks" in response_rule
        assert "Do not return a complete program" in response_rule
        assert "Return exactly one non-empty Python program" in original.observation
    finally:
        standalone.close()
        wrapped.close()


def test_math_diff_environment_rejects_a_partially_matching_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:

    evaluator = _EvaluatingEnvironment()

    diffs = [("b", "B"), ("missing", "X")]

    def apply_diff(parent: str, _response: str) -> str:
        return parent.replace("b", "B")

    monkeypatch.setattr(
        math_resources,
        "_load_math_diff_tools",
        lambda: (apply_diff, lambda _response: diffs, lambda _diffs: "two changes"),
    )
    environment = math_resources._MathDiffEnvironment(
        evaluator,
        {
            "parent_solution": "a\nb\nc\n",
            "parent_program_id": "parent-1",
            "max_solution_length": 60_000,
        },
    )
    response = SimpleNamespace(
        content=(
            "<<<<<<< SEARCH\nb\n=======\nB\n>>>>>>> REPLACE\n"
            "<<<<<<< SEARCH\nmissing\n=======\nX\n>>>>>>> REPLACE"
        )
    )

    assert environment.project_response(response) == ""
    transition = environment.step("")

    assert evaluator.actions == []
    assert transition.success is False
    assert transition.termination_reason == "invalid_diff"
    assert transition.metadata["math_diff_block_count"] == 2
    assert transition.metadata["math_matched_diff_block_count"] == 1
    assert "block 2 of 2" in transition.metadata["math_mutation_error"]


def test_math_diff_environment_accepts_sequentially_matching_blocks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    applied: list[tuple[str, str]] = []

    evaluator = _EvaluatingEnvironment()

    diffs = [("a", "b"), ("b", "c")]

    def apply_diff(parent: str, response: str) -> str:
        applied.append((parent, response))
        return "c\n"

    monkeypatch.setattr(
        math_resources,
        "_load_math_diff_tools",
        lambda: (apply_diff, lambda _response: diffs, lambda _diffs: "two changes"),
    )
    environment = math_resources._MathDiffEnvironment(
        evaluator,
        {
            "parent_solution": "a\n",
            "parent_program_id": "parent-1",
            "max_solution_length": 60_000,
        },
    )

    action = environment.project_response(SimpleNamespace(content="two valid blocks"))
    transition = environment.step(action)

    assert applied == [("a\n", "two valid blocks")]
    assert action == "<program>\nc\n\n</program>"
    assert transition.success is True
    assert transition.metadata["math_diff_block_count"] == 2
    assert transition.metadata["math_matched_diff_block_count"] == 2
    assert transition.metadata["math_mutation_error"] is None


def test_math_diff_environment_rejects_an_oversized_materialized_solution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:

    evaluator = _EvaluatingEnvironment()

    monkeypatch.setattr(
        math_resources,
        "_load_math_diff_tools",
        lambda: (lambda _parent, _response: "abcdef", lambda _response: [("a", "abcdef")], str),
    )
    environment = math_resources._MathDiffEnvironment(
        evaluator,
        {
            "parent_solution": "a",
            "parent_program_id": "parent-1",
            "max_solution_length": 5,
        },
    )

    assert environment.project_response(SimpleNamespace(content="diff")) == ""
    transition = environment.step("")

    assert evaluator.actions == []
    assert transition.success is False
    assert transition.termination_reason == "invalid_diff"
    assert "length 6 exceeds" in transition.metadata["math_mutation_error"]
