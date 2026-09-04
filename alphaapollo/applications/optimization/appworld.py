# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""AppWorld-owned scoring and bounded public reflection evidence."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from hashlib import sha256
from typing import Any

from alphaapollo.applications.optimization.adapters.workflow.runtime import (
    _terminal_transition,
    terminal_transition_evidence,
)
from alphaapollo.workflows.config import RunConfig
from alphaapollo.workflows.records import WorkflowResult
from alphahebe.control import ExecutionEvidence

APPWORLD_EVALUATOR_ID = "appworld-official-v1"
MAX_APPWORLD_FEEDBACK_CHARS = 4096
_FEEDBACK_SPLITS = frozenset({"train", "dev"})


class AppWorldOfficialScorer:
    """Return official strict task success and evaluator-safe feedback."""

    thread_safe = False

    def __call__(self, result: WorkflowResult) -> tuple[float, str]:
        transition = _terminal_transition(result)
        success, split, evaluation = _official_result(transition.metadata)
        if split not in _FEEDBACK_SPLITS:
            raise ValueError("AppWorld feedback is allowed only for train and dev tasks")
        feedback = _public_feedback(
            evaluation=evaluation,
            execution_error=transition.metadata.get("execution_error"),
        )
        return (1.0 if success else 0.0), feedback


def appworld_official_evidence(
    candidate_id: str,
    artifact_digest: str,
    config: RunConfig,
    results: list[WorkflowResult],
    *,
    evaluator_id: str = APPWORLD_EVALUATOR_ID,
    wall_seconds: float,
) -> ExecutionEvidence:
    """Build promotion evidence using only official AppWorld strict success."""

    if evaluator_id != APPWORLD_EVALUATOR_ID:
        raise ValueError(f"AppWorld evidence requires evaluator {APPWORLD_EVALUATOR_ID!r}")
    if config.environment.type != "appworld":
        raise ValueError("AppWorld evidence requires environment.type appworld")
    if not results:
        raise ValueError("Workflow produced no AppWorld results")
    successes: list[bool] = []
    for result in results:
        transition = _terminal_transition(result)
        success, split, _evaluation = _official_result(transition.metadata)
        if split != "dev":
            raise ValueError("AppWorld promotion evidence must use only the dev split")
        successes.append(success)
    evidence = terminal_transition_evidence(
        candidate_id,
        artifact_digest,
        config,
        results,
        evaluator_id=evaluator_id,
        wall_seconds=wall_seconds,
    )
    rewards = tuple(1.0 if success else 0.0 for success in successes)
    return replace(
        evidence,
        evaluator_digest=sha256(APPWORLD_EVALUATOR_ID.encode("utf-8")).hexdigest(),
        score=sum(rewards) / len(rewards),
        rewards=rewards,
        successes=tuple(successes),
    )


def _official_result(
    metadata: Mapping[str, Any],
) -> tuple[bool, str, Mapping[str, Any]]:
    split = metadata.get("split")
    if not isinstance(split, str):
        raise ValueError("AppWorld terminal metadata has no split")
    evaluation = metadata.get("official_evaluation")
    if not isinstance(evaluation, Mapping):
        raise ValueError("AppWorld terminal metadata has no official evaluation")
    success = evaluation.get("success")
    if not isinstance(success, bool):
        raise ValueError("AppWorld official evaluation has no strict success boolean")
    return success, split, evaluation


def _public_feedback(*, evaluation: Mapping[str, Any], execution_error: Any) -> str:
    pass_count = _count(evaluation.get("pass_count"))
    fail_count = _count(evaluation.get("fail_count"))
    lines = [f"Official evaluator: {pass_count} passed; {fail_count} failed."]
    if isinstance(execution_error, str) and execution_error.strip():
        lines.append(f"Latest REPL error: {execution_error.strip()}")
    failures = evaluation.get("failures")
    if isinstance(failures, list):
        for item in failures:
            if not isinstance(item, Mapping):
                continue
            requirement = item.get("requirement")
            label = item.get("label")
            if not isinstance(requirement, str) or not requirement.strip():
                continue
            label_text = f" [{label.strip()}]" if isinstance(label, str) and label.strip() else ""
            lines.append(f"Unmet{label_text}: {requirement.strip()}")
    return "\n".join(lines)[:MAX_APPWORLD_FEEDBACK_CHARS]


def _count(value: Any) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else 0


__all__ = [
    "APPWORLD_EVALUATOR_ID",
    "MAX_APPWORLD_FEEDBACK_CHARS",
    "AppWorldOfficialScorer",
    "appworld_official_evidence",
]
