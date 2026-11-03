"""Single-step Circle Packing Environment."""

from __future__ import annotations

import math
import time
from typing import Any

from alphaapollo.common.environment.base import (
    BaseEnvironment,
    EnvironmentContext,
    EnvironmentInitResult,
    EnvironmentTransition,
)
from alphaapollo.common.environment.circle_packing.evaluation import (
    CIRCLE_COUNT,
    CONSTRAINT_TOLERANCE,
    TARGET_SUM_RADII,
    evaluate_packing,
)
from alphaapollo.common.environment.circle_packing.projection import project_program
from alphaapollo.common.environment.circle_packing.runner import (
    DEFAULT_CIRCLE_PACKING_IMAGE,
    DEFAULT_TIMEOUT_SECONDS,
    CandidateRunner,
    SandboxedCandidateRunner,
)
from alphaapollo.common.execution import ExecutionContext

_UPSTREAM_COMMIT = "411fb59c886c18704caaffb611e17cf9e7d824d2"
_TASK_PROMPT = f"""\
Write a deterministic Python program that packs exactly {CIRCLE_COUNT} variable-radius circles
inside the unit square [0, 1]^2 and maximizes the sum of their radii. Every circle must stay
inside the square and circles must not overlap. Constraint checks use a tolerance of
{CONSTRAINT_TOLERANCE:g}.

Your program must define this interface:

    run_packing() -> (centers, radii, reported_sum)

`centers` must be convertible to a finite numeric array with shape ({CIRCLE_COUNT}, 2), `radii`
to a finite numeric array with shape ({CIRCLE_COUNT},), and `reported_sum` to a finite number.
The evaluator independently recomputes the radius sum. A valid result receives
`combined_score = sum(radii) / {TARGET_SUM_RADII:g}`; this score is not capped at 1, so a
packing that exceeds the reference target receives a score above 1. Invalid programs receive zero.

Return exactly one non-empty Python program inside <program>...</program>. The program runs once
in an isolated no-network container with a {{timeout_s:g}}-second timeout. NumPy and SciPy are
available; visualization is not part of evaluation.
"""


class CirclePackingEnvironment(BaseEnvironment[str, str]):
    """Evaluate one OpenEvolve-compatible circle-packing constructor."""

    def __init__(
        self,
        *,
        runner: CandidateRunner | None = None,
        sandbox_image: str = DEFAULT_CIRCLE_PACKING_IMAGE,
        timeout_s: float = DEFAULT_TIMEOUT_SECONDS,
        execution_control=None,
    ) -> None:
        if (
            isinstance(timeout_s, bool)
            or not isinstance(timeout_s, (int, float))
            or not math.isfinite(timeout_s)
            or timeout_s <= 0
        ):
            raise ValueError("timeout_s must be a finite positive number")
        self._runner = (
            runner
            if runner is not None
            else SandboxedCandidateRunner(
                image=sandbox_image,
                timeout_s=timeout_s,
            )
        )
        self._timeout_s = float(timeout_s)
        self._execution_control = execution_control
        self._context: EnvironmentContext | None = None
        self._active = False
        self._closed = False

    def init(self, context: EnvironmentContext) -> EnvironmentInitResult:
        if not isinstance(context, EnvironmentContext):
            raise TypeError("CirclePackingEnvironment.init expects EnvironmentContext")
        if self._active or self._closed:
            raise RuntimeError("circle-packing environment cannot initialize in its current state")
        self._context = context
        self._active = True
        observation = _TASK_PROMPT.format(timeout_s=self._timeout_s)
        if context.user_prompt.strip():
            observation += f"\nTask-specific instruction:\n{context.user_prompt.strip()}\n"
        return EnvironmentInitResult(
            observation=observation,
            metadata={
                "benchmark": "circle_packing",
                "circle_count": CIRCLE_COUNT,
                "target_sum_radii": TARGET_SUM_RADII,
                "constraint_tolerance": CONSTRAINT_TOLERANCE,
                "candidate_timeout_s": self._timeout_s,
                "upstream_commit": _UPSTREAM_COMMIT,
            },
        )

    def step(self, action: str) -> EnvironmentTransition:
        if not self._active or self._closed or self._context is None:
            raise RuntimeError("circle-packing environment must be active before step")
        self._active = False
        program, response_format_valid = project_program(action)
        if not response_format_valid:
            return _failure_transition(
                "invalid_response_format",
                "response must contain exactly one non-empty <program> block",
                response_format_valid=False,
            )

        workspace_snapshot_ref = self._context.metadata.get("workspace_snapshot_ref")
        if workspace_snapshot_ref is not None and not isinstance(workspace_snapshot_ref, str):
            return _failure_transition(
                "internal_error",
                "workspace_snapshot_ref metadata must be a string",
                response_format_valid=True,
            )
        timeout_s = self._timeout_s
        if self._execution_control is not None:
            remaining = self._execution_control.remaining_seconds()
            if remaining is not None:
                timeout_s = min(timeout_s, remaining)
        execution_context = ExecutionContext(
            session_id=self._context.session_id,
            branch_id=self._context.branch_id,
            workspace_snapshot_ref=workspace_snapshot_ref,
            actor=self._context.actor,
            mode=str(self._context.environment_config.get("execution_mode", "isolated")),
            timeout_s=timeout_s,
        )
        started = time.perf_counter()
        run = self._runner.run(program, execution_context)
        if self._execution_control is not None:
            self._execution_control.check()
        elapsed = time.perf_counter() - started
        if not run.succeeded:
            reason = "candidate_timeout" if run.failure_code == "timeout" else "candidate_error"
            if run.failure_code == "sandbox_unavailable":
                reason = "internal_error"
            return _failure_transition(
                reason,
                run.failure_message or "candidate execution failed",
                response_format_valid=True,
                metadata={
                    "failure_code": run.failure_code,
                    "eval_time": elapsed,
                    **run.metadata,
                },
            )

        evaluation = evaluate_packing(run.payload)
        metadata = {
            **evaluation.to_metadata(),
            "eval_time": elapsed,
            **run.metadata,
        }
        if not evaluation.valid:
            return EnvironmentTransition(
                observation=evaluation.failure_message or "Invalid circle packing.",
                reward=0.0,
                done=True,
                success=False,
                response_format_valid=True,
                env_action_valid=False,
                termination_reason="invalid_packing",
                metadata=metadata,
            )
        return EnvironmentTransition(
            observation=(
                f"Valid packing: sum_radii={evaluation.sum_radii:.12g}, "
                f"combined_score={evaluation.combined_score:.12g}."
            ),
            reward=evaluation.combined_score,
            done=True,
            success=True,
            response_format_valid=True,
            env_action_valid=True,
            termination_reason="success",
            metadata=metadata,
        )

    def project_response(self, response: object) -> str:
        """Project a Generation response to the task's tagged source text."""

        content = getattr(response, "content", None)
        if not isinstance(content, str):
            raise TypeError("Generation response content must be a string")
        return content

    def terminate(self, reason: str = "runtime_requested") -> None:
        super().terminate(reason)
        self._active = False

    def close(self) -> None:
        self._active = False
        self._closed = True


def _failure_transition(
    reason: str,
    message: str,
    *,
    response_format_valid: bool,
    metadata: dict[str, Any] | None = None,
) -> EnvironmentTransition:
    details = {
        "sum_radii": 0.0,
        "target_ratio": 0.0,
        "validity": 0.0,
        "combined_score": 0.0,
        **(metadata or {}),
    }
    return EnvironmentTransition(
        observation=message,
        reward=0.0,
        done=True,
        success=False,
        response_format_valid=response_format_valid,
        env_action_valid=False,
        termination_reason=reason,
        metadata=details,
    )
