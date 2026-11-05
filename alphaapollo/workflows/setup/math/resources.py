"""Math-owned composition and SEARCH/REPLACE adaptation.

Shared composition dispatches here before acquisition. The shared owned-Environment
wrapper retains lifecycle ownership; the mutation adapter delegates cleanup to its
wrapped evaluator. SkyDiscover remains lazily imported.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

from alphaapollo.tool_execution.environments.base import (
    EnvironmentInitResult,
    EnvironmentTransition,
)
from alphaapollo.workflows.config import (
    ConfigError,
    ResourceConfig,
    RunConfig,
    _closed_options,
    _non_empty_string,
)


def validate_memory_composition(config: RunConfig) -> None:
    memory = config.memory
    if memory is None or memory.adapter != "math":
        return
    from alphaapollo.workflows.memory.math import validate_math_memory_composition

    try:
        validate_math_memory_composition(
            memory,
            workflow=config.workflow,
            environment_type=config.environment.type,
        )
    except (TypeError, ValueError, RuntimeError) as exc:
        raise ConfigError(f"invalid MathMemory composition: {exc}") from exc


def adapt_environment(environment: object, task: object) -> object:
    """Bind the memory-selected parent to a Circle Packing evaluation."""
    metadata = getattr(task, "metadata", {})
    projection = metadata.get("math_mutation_projection") if isinstance(metadata, Mapping) else None
    if projection is None:
        return environment
    if not isinstance(projection, Mapping):
        raise ConfigError("math_mutation_projection task metadata must be a mapping")
    return _MathDiffEnvironment(environment, projection)


class _MathDiffEnvironment:
    """Materialize one SkyDiscover SEARCH/REPLACE mutation before evaluation."""

    def __init__(self, environment: object, projection: Mapping[str, object]) -> None:
        parent = projection.get("parent_solution")
        parent_program_id = projection.get("parent_program_id")
        max_solution_length = projection.get("max_solution_length")
        if not isinstance(parent, str) or not parent.strip():
            raise ConfigError("Math diff projection requires a non-empty parent solution")
        if not isinstance(parent_program_id, str) or not parent_program_id.strip():
            raise ConfigError("Math diff projection requires a parent program id")
        if (
            isinstance(max_solution_length, bool)
            or not isinstance(max_solution_length, int)
            or max_solution_length < 1
        ):
            raise ConfigError("Math diff projection requires a positive max_solution_length")
        self._environment = environment
        self._parent = parent
        self._parent_program_id = parent_program_id
        self._max_solution_length = max_solution_length
        self._materialized_action: str | None = None
        self._mutation_error: str | None = None
        self._changes_summary: str | None = None
        self._raw_response_sha256: str | None = None
        self._diff_block_count = 0
        self._matched_diff_block_count = 0

    def init(self, context: object) -> EnvironmentInitResult:
        initial = self._environment.init(context)  # type: ignore[attr-defined]
        if not isinstance(initial, EnvironmentInitResult) or not isinstance(
            initial.observation, str
        ):
            raise TypeError("Math diff environment requires a text EnvironmentInitResult")
        # The wrapped evaluator consumes a complete program; the agent produces
        # a mutation. Scope its standalone format instruction to that boundary.
        return replace(
            initial,
            observation=(
                "This Math workflow submits mutations to AlphaApollo. The following "
                "contract describes the materialized program consumed by the evaluator, "
                "not the format of your response.\n\n"
                f"<canonical_evaluator_contract>\n{initial.observation}\n"
                "</canonical_evaluator_contract>\n\n"
                "Return only SEARCH/REPLACE blocks that apply exactly to the selected "
                "parent in the SkyDiscover context. AlphaApollo applies your blocks "
                "and wraps the resulting program for the evaluator. Do not return a "
                "complete program or <program> block in your response."
            ),
        )

    def project_response(self, response: object) -> str:
        content = getattr(response, "content", None)
        if not isinstance(content, str):
            raise TypeError("Generation response content must be a string")
        self._materialized_action = None
        self._mutation_error = None
        self._changes_summary = None
        self._diff_block_count = 0
        self._matched_diff_block_count = 0
        self._raw_response_sha256 = hashlib.sha256(content.encode("utf-8")).hexdigest()
        apply_diff, extract_diffs, format_diff_summary = _load_math_diff_tools()

        diffs = extract_diffs(content)
        self._diff_block_count = len(diffs)
        if not diffs:
            self._mutation_error = "No valid SEARCH/REPLACE blocks found in response"
            self._materialized_action = None
            return ""
        self._changes_summary = format_diff_summary(diffs)
        self._matched_diff_block_count = _matched_math_diff_block_count(self._parent, diffs)
        if self._matched_diff_block_count != self._diff_block_count:
            unmatched = self._matched_diff_block_count + 1
            self._mutation_error = (
                f"Diff SEARCH block {unmatched} of {self._diff_block_count} did not match "
                "the selected parent after preceding replacements"
            )
            self._materialized_action = None
            return ""
        child = apply_diff(self._parent, content)
        if child == self._parent:
            self._mutation_error = (
                "Diff SEARCH blocks did not match the selected parent; no changes were applied"
            )
            self._materialized_action = None
            return ""
        if len(child) > self._max_solution_length:
            self._mutation_error = (
                f"Materialized solution length {len(child)} exceeds the configured maximum "
                f"of {self._max_solution_length}"
            )
            self._materialized_action = None
            return ""
        self._materialized_action = f"<program>\n{child}\n</program>"
        return self._materialized_action

    def step(self, action: object) -> object:
        metadata = {
            "math_mutation_mode": "search_replace",
            "math_parent_program_id": self._parent_program_id,
            "math_parent_sha256": hashlib.sha256(self._parent.encode("utf-8")).hexdigest(),
            "math_raw_response_sha256": self._raw_response_sha256,
            "math_changes_summary": self._changes_summary,
            "math_mutation_error": self._mutation_error,
            "math_diff_block_count": self._diff_block_count,
            "math_matched_diff_block_count": self._matched_diff_block_count,
        }
        if self._mutation_error is not None:
            return EnvironmentTransition(
                observation=self._mutation_error,
                reward=0.0,
                done=True,
                success=False,
                response_format_valid=False,
                env_action_valid=False,
                termination_reason="invalid_diff",
                metadata=metadata,
                executed_action=None,
            )
        transition = self._environment.step(action)  # type: ignore[attr-defined]
        if not hasattr(transition, "metadata"):
            raise TypeError("Math diff Environment returned a transition without metadata")
        metadata = {**dict(transition.metadata), **metadata}
        return replace(
            transition,
            metadata=metadata,
            executed_action=self._materialized_action,
        )

    def terminate(self, reason: str = "workflow_shutdown") -> None:
        terminate = getattr(self._environment, "terminate", None)
        if callable(terminate):
            terminate(reason)

    def close(self) -> None:
        close = getattr(self._environment, "close", None)
        if callable(close):
            close()


def _load_math_diff_tools() -> tuple[Any, Any, Any]:
    try:
        from skydiscover.utils.code_utils import (
            apply_diff,
            extract_diffs,
            format_diff_summary,
        )
    except ImportError as exc:
        raise RuntimeError("Math diff projection requires the pinned SkyDiscover extra") from exc
    return apply_diff, extract_diffs, format_diff_summary


def _matched_math_diff_block_count(
    original: str,
    diffs: Sequence[tuple[str, str]],
) -> int:
    """Count the exact sequential SEARCH matches without materializing a partial child."""

    result_lines = original.split("\n")
    matched = 0
    for search_text, replace_text in diffs:
        search_lines = search_text.split("\n")
        replace_lines = replace_text.split("\n")
        for index in range(len(result_lines) - len(search_lines) + 1):
            if result_lines[index : index + len(search_lines)] == search_lines:
                result_lines[index : index + len(search_lines)] = replace_lines
                matched += 1
                break
        else:
            break
    return matched


def validate_circle_packing(resource: ResourceConfig) -> None:
    """Validate evaluator options before any resources are acquired."""
    from alphaapollo.domains.math.circle_packing import DEFAULT_TIMEOUT_SECONDS

    options = _closed_options(
        resource.options,
        allowed={"sandbox_image", "timeout_s"},
        required=set(),
        where="environment.options",
    )
    _non_empty_string(
        options.get("sandbox_image", "alphaapollo-circle-packing:py311"),
        "environment.options.sandbox_image",
    )
    timeout = options.get("timeout_s", DEFAULT_TIMEOUT_SECONDS)
    if (
        isinstance(timeout, bool)
        or not isinstance(timeout, (int, float))
        or not math.isfinite(timeout)
        or timeout <= 0
    ):
        raise ConfigError("environment.options.timeout_s must be finite and positive")
    return


def build_circle_packing(options: Mapping[str, Any], *, execution_control=None) -> object:
    """Construct the evaluator; its caller retains cleanup ownership."""
    from alphaapollo.domains.math.circle_packing import (
        DEFAULT_TIMEOUT_SECONDS,
        CirclePackingEnvironment,
    )

    return CirclePackingEnvironment(
        sandbox_image=options.get("sandbox_image", "alphaapollo-circle-packing:py311"),
        timeout_s=options.get("timeout_s", DEFAULT_TIMEOUT_SECONDS),
        execution_control=execution_control,
    )


def validate_private_final(workflow, target):
    """Private judge output must never become input to another workflow step."""
    roles = {role.id: role for role in workflow.roles}
    finish = next((step for step in workflow.steps if step.id == "finish"), None)
    if (
        finish is None
        or finish.kind != "verifier"
        or roles[finish.role].target != target
        or not finish.output
        or any(edge.source == "finish" for edge in workflow.transitions)
    ):
        raise ValueError("private_final requires a terminal output verifier step named finish")
