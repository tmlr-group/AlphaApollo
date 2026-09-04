from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from alphaapollo.applications.optimization.appworld import (
    APPWORLD_EVALUATOR_ID,
    MAX_APPWORLD_FEEDBACK_CHARS,
    AppWorldOfficialScorer,
    appworld_official_evidence,
)
from alphaapollo.common.environment import EnvironmentTransition
from alphaapollo.reasoning.runtime import AgentResult, AgentTurn
from alphaapollo.workflows.config import parse_run_config
from alphaapollo.workflows.records import StepResult, WorkflowResult


def _config(tmp_path: Path):  # noqa: ANN202 - fixture helper
    return parse_run_config(
        {
            "version": 1,
            "workflow": {
                "version": 1,
                "name": "appworld",
                "roles": [
                    {
                        "id": "solver",
                        "target": "solver",
                        "system_prompt": "solve the task",
                        "tools": [],
                    }
                ],
                "steps": [{"id": "solve", "kind": "agent", "role": "solver", "output": True}],
                "entry_step": "solve",
            },
            "dataset": {"path": "tasks.jsonl"},
            "runtimes": {
                "solver": {
                    "type": "alphaapollo",
                    "options": {
                        "backend": {"type": "fake"},
                        "model": "test-model",
                    },
                }
            },
            "verifiers": {},
            "environment": {
                "type": "appworld",
                "options": {
                    "root": str(tmp_path),
                    "python_executable": str(tmp_path / "python"),
                    "experiment_prefix": "test",
                },
            },
            "output": {"directory": "out", "format": "jsonl"},
        },
        base_dir=tmp_path,
    )


def _result(
    *,
    success: bool,
    split: str = "train",
    failures: list[dict[str, object]] | None = None,
    extra_evaluation: dict[str, object] | None = None,
    execution_error: str | None = None,
) -> WorkflowResult:
    evaluation: dict[str, object] = {
        "success": success,
        "pass_count": 3 if success else 2,
        "fail_count": 0 if success else 1,
        "passes": [],
        "failures": failures or [],
    }
    evaluation.update(extra_evaluation or {})
    metadata: dict[str, object] = {
        "split": split,
        "official_evaluation": evaluation,
    }
    if execution_error is not None:
        metadata["execution_error"] = execution_error
    transition = EnvironmentTransition(
        observation="done",
        reward=0.25,
        done=True,
        success=success,
        termination_reason="completed",
        metadata=metadata,
    )
    response = SimpleNamespace(
        finish_reason="stop",
        usage={"prompt_tokens": 5, "completion_tokens": 7},
        tool_calls=(),
    )
    task_id = f"task-{int(success)}"
    agent = AgentResult(
        task_id=f"appworld:{task_id}:solve:1",
        final_text="code",
        turns=(AgentTurn(0, object(), response, transition),),
    )
    return WorkflowResult(
        input_id=task_id,
        workflow_name="appworld",
        steps=(StepResult(task_id, "solve", "solver", 1, 0, agent),),
        output=agent,
        selected_step_id="solve",
        selected_branch_index=0,
        status="completed",
    )


def test_search_score_uses_official_strict_success_and_public_feedback() -> None:
    scorer = AppWorldOfficialScorer()

    score, feedback = scorer(
        _result(
            success=False,
            failures=[{"requirement": "Create the requested meeting", "label": "calendar"}],
            execution_error="NameError: calendar is not defined",
        )
    )

    assert score == 0.0
    assert "2 passed; 1 failed" in feedback
    assert "NameError" in feedback
    assert "[calendar]" in feedback
    assert "Create the requested meeting" in feedback


def test_feedback_is_bounded_and_ignores_sensitive_evaluator_fields() -> None:
    sentinel = "DO-NOT-LEAK-SOLUTION"
    failures = [{"requirement": "x" * 6000, "label": "long"}]
    scorer = AppWorldOfficialScorer()

    _, feedback = scorer(
        _result(
            success=False,
            failures=failures,
            extra_evaluation={
                "trace": sentinel,
                "ground_truth_answer": sentinel,
                "setup": sentinel,
                "solution": sentinel,
                "database": sentinel,
            },
        )
    )

    assert len(feedback) == MAX_APPWORLD_FEEDBACK_CHARS
    assert sentinel not in feedback


def test_test_normal_feedback_is_forbidden() -> None:
    with pytest.raises(ValueError, match="only for train and dev"):
        AppWorldOfficialScorer()(_result(success=True, split="test_normal"))


def test_promotion_evidence_uses_dev_official_success_not_transition_reward(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path)

    evidence = appworld_official_evidence(
        "candidate",
        "digest",
        config,
        [_result(success=True, split="dev"), _result(success=False, split="dev")],
        evaluator_id=APPWORLD_EVALUATOR_ID,
        wall_seconds=1.5,
    )

    assert evidence.score == 0.5
    assert evidence.rewards == (1.0, 0.0)
    assert evidence.successes == (True, False)
    assert evidence.cost.prompt_tokens == 10
    assert evidence.cost.completion_tokens == 14


@pytest.mark.parametrize("split", ["train", "test_normal"])
def test_promotion_evidence_refuses_non_dev_splits(tmp_path: Path, split: str) -> None:
    with pytest.raises(ValueError, match="only the dev split"):
        appworld_official_evidence(
            "candidate",
            "digest",
            _config(tmp_path),
            [_result(success=True, split=split)],
            wall_seconds=1.0,
        )
