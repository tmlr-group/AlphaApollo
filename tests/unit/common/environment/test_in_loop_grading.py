from __future__ import annotations

import pytest

from alphaapollo.tool_execution.environments.base import EnvironmentContext
from alphaapollo.tool_execution.environments.default import DefaultEnvironment, TextOnlyToolBridge


def _environment(grader_id: str | None) -> DefaultEnvironment:
    return DefaultEnvironment(tool_bridge=TextOnlyToolBridge(), grader_id=grader_id)


def _context(payload: dict | None) -> EnvironmentContext:
    return EnvironmentContext(
        session_id="s0",
        actor="solver",
        system_prompt="Solve it.",
        user_prompt="What is 40 + 2?",
        task_payload=payload or {},
    )


def _run(environment: DefaultEnvironment, answer: str) -> float:
    environment.init(_context({"answer": "42"}))
    transition = environment.step(answer)
    environment.close()
    return transition["reward"]


def test_graded_environment_rewards_a_correct_final_answer() -> None:
    assert _run(_environment("integer_answer"), "So the answer is \\boxed{42}") == 1.0


def test_graded_environment_gives_no_reward_for_a_wrong_answer() -> None:
    assert _run(_environment("integer_answer"), "So the answer is \\boxed{41}") == 0.0


@pytest.mark.parametrize(
    ("response", "expected_reward"),
    [
        ("The answer is 42.", 1.0),
        ("The answer is 42.0.", 1.0),
        ("The answer is 42.5.", 0.0),
        ("The answer is 42/2.", 0.0),
        ("Final answer: 42-1", 0.0),
        ("First I thought the answer is 42, actually the final answer is 42.5.", 0.0),
        ("The answer is 42. Wait, final answer: unknown.", 0.0),
        ("Answer:\n42.", 1.0),
        ("Answer:\n42.5", 0.0),
        ("Answer:\n42/2", 0.0),
        ("#### 42", 1.0),
        ('{"reasoning": "earlier 41", "final_answer": 42}', 1.0),
    ],
)
def test_graded_environment_does_not_truncate_declared_candidates(
    response: str, expected_reward: float
) -> None:
    assert _run(_environment("integer_answer"), response) == expected_reward


def test_graded_environment_rewards_signed_integer_declaration() -> None:
    environment = _environment("integer_answer")
    environment.init(_context({"answer": "-7"}))
    transition = environment.step("Therefore the final answer is -7.")
    environment.close()
    assert transition["reward"] == 1.0


def test_math_equal_agrees_with_extracted_candidates() -> None:
    from alphaapollo.domains.math.answers.equivalence import math_equal
    from alphaapollo.reasoning.verification.answers import extract_final_answer

    assert math_equal(extract_final_answer("The answer is 42."), "42") is True
    assert math_equal(extract_final_answer("The answer is 42.0."), "42") is True
    assert math_equal(extract_final_answer("The answer is 42.5."), "42") is False
    assert math_equal(extract_final_answer("The answer is 42/2."), "42") is False
    assert math_equal(extract_final_answer("Final answer: 42-1"), "42") is False


@pytest.mark.parametrize(
    ("response", "expected_reward"),
    [
        ("The answer is 42.", 1.0),
        ("The answer is 42.0.", 1.0),
        ("The answer is 42.5.", 0.0),
        ("The answer is 42/2.", 0.0),
        ("Final answer: 42-1", 0.0),
        ("First I thought the answer is 42, actually the final answer is 42.5.", 0.0),
        ("The answer is 42. Wait, final answer: unknown.", 0.0),
        ("Answer:\n42.", 1.0),
        ("Answer:\n42.5", 0.0),
        ("Answer:\n42/2", 0.0),
    ],
)
def test_math_expression_graded_environment_does_not_truncate_declared_candidates(
    response: str, expected_reward: float
) -> None:
    pytest.importorskip("sympy")
    assert _run(_environment("math_expression"), response) == expected_reward


def test_an_unscoreable_answer_is_zero_rather_than_a_penalty() -> None:
    # Failing to state an answer is not evidence of doing worse than answering
    # incorrectly, so it must not be distinguishable as a penalty.
    assert _run(_environment("integer_answer"), "I could not finish.") == 0.0


def test_an_ungraded_environment_stays_reward_free() -> None:
    assert _run(_environment(None), "So the answer is \\boxed{42}") == 0.0


def test_gold_is_ignored_when_no_grader_is_configured() -> None:
    environment = _environment(None)
    environment.init(_context({"answer": "42"}))
    try:
        assert environment._gold is None
    finally:
        environment.close()


def test_an_unknown_grader_fails_at_construction() -> None:
    # Discovering this at the first terminal step would waste a whole matrix.
    with pytest.raises(ValueError, match="unknown grader_id"):
        _environment("no_such_grader")


def test_an_environment_graded_id_fails_at_construction() -> None:
    # It resolves, so only the offline-scoreable gate can catch it; without
    # that check the refusal moved to the first terminal step (#256 review).
    with pytest.raises(ValueError, match="execution backend's success"):
        _environment("environment_success")


def test_a_non_string_gold_is_rejected() -> None:
    environment = _environment("integer_answer")
    with pytest.raises(ValueError, match="task_payload"):
        environment.init(_context({"answer": 42}))
