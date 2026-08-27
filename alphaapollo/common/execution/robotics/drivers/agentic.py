# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Runtime-neutral Agentic evaluation adapters.

This module has no dependency on ``alphaapollo.reasoning``.  Workflows injects
an episode runner and a public VLA adapter; Common owns only validation,
replanning, deadlines, and the JSON-safe outcome passed back to the evaluator.
"""

from __future__ import annotations

import math
import threading
from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from alphaapollo.common.artifacts.schemas import require_json_value
from alphaapollo.common.execution.robotics.interaction import EpisodeInteraction
from alphaapollo.common.execution.robotics.schemas import PublicRobotObservation

if TYPE_CHECKING:
    from alphaapollo.common.execution.tools.robotics.vla import VLARequest, VLAResult

__all__ = [
    "AgentEpisodeRunner",
    "AgenticEvaluationDriver",
    "AgenticRunFailure",
    "AgenticRunOutcome",
    "AgenticVLAProvider",
]


@runtime_checkable
class _PublicVLAAdapter(Protocol):
    def infer(
        self,
        *,
        observation: PublicRobotObservation,
        prompt: str,
    ) -> VLAResult: ...


@runtime_checkable
class AgentEpisodeRunner(Protocol):
    """Workflows-owned bridge from one interaction to one Agent trajectory."""

    def __call__(self, interaction: EpisodeInteraction) -> AgenticRunOutcome: ...


class AgenticRunFailure(RuntimeError):
    """Agent episode failure carrying the JSON evidence completed before it failed."""

    def __init__(self, message: str, *, evidence: Mapping[str, Any]) -> None:
        if not isinstance(message, str) or not message.strip():
            raise ValueError("AgenticRunFailure message must be non-empty")
        self.evidence = MappingProxyType(
            _json_mapping(evidence, path="$.agentic_run_failure.evidence")
        )
        super().__init__(message.strip())


def _non_negative_int(value: object, *, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return value


def _positive_int(value: object, *, name: str) -> int:
    normalized = _non_negative_int(value, name=name)
    if normalized == 0:
        raise ValueError(f"{name} must be positive")
    return normalized


def _json_mapping(value: Mapping[str, Any], *, path: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{path} must be a mapping")
    copied = deepcopy(dict(value))
    require_json_value(copied, path=path)
    return copied


@dataclass(frozen=True, slots=True)
class AgenticRunOutcome:
    """Reasoning-independent result of one injected Agent episode runner."""

    termination_reason: str
    usage: Mapping[str, int] = field(default_factory=dict)
    evidence: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.termination_reason, str) or not self.termination_reason.strip():
            raise ValueError("termination_reason must be a non-empty string")
        if not isinstance(self.usage, Mapping):
            raise TypeError("usage must be a mapping")
        usage: dict[str, int] = {}
        for key, value in self.usage.items():
            if not isinstance(key, str) or not key.strip():
                raise ValueError("usage keys must be non-empty strings")
            usage[key] = _non_negative_int(value, name=f"usage.{key}")
        evidence = _json_mapping(self.evidence, path="$.evidence")
        object.__setattr__(self, "termination_reason", self.termination_reason.strip())
        object.__setattr__(self, "usage", MappingProxyType(usage))
        object.__setattr__(self, "evidence", MappingProxyType(evidence))


class AgenticEvaluationDriver:
    """Run one injected Agent trajectory against a controller interaction."""

    def __init__(self, runner: AgentEpisodeRunner) -> None:
        if not callable(runner):
            raise TypeError("runner must be callable")
        self._runner = runner

    def run_episode(self, interaction: EpisodeInteraction) -> AgenticRunOutcome:
        if not isinstance(interaction, EpisodeInteraction):
            raise TypeError("interaction must be an EpisodeInteraction")
        interaction.raise_if_fatal()
        try:
            outcome = self._runner(interaction)
            if not isinstance(outcome, AgenticRunOutcome):
                raise TypeError("Agent episode runner must return AgenticRunOutcome")
            interaction.raise_if_fatal()
            return outcome
        except Exception as exc:
            interaction.latch_fatal(exc)
            raise

    def close(self) -> None:
        """The injected Workflows runner owns its run-scoped resources."""

        return None


class AgenticVLAProvider:
    """Expose fixed native chunks to ``vla_act`` through Profile replanning.

    Each successful adapter call must return the complete native chunk.  This
    consumer then exposes at most ``replan_steps`` actions (and never more than
    the tool's remaining ``max_actions`` budget).  Calls are never retried.  A
    failure permanently poisons this provider and invokes the injected poison
    and close hooks exactly once.
    """

    def __init__(
        self,
        *,
        adapter: _PublicVLAAdapter,
        prediction_horizon: int,
        replan_steps: int,
        remaining_policy_steps: Callable[[], int] | None = None,
        poison: Callable[[BaseException], None] | None = None,
        close_on_fatal: Callable[[], None] | None = None,
    ) -> None:
        if not isinstance(adapter, _PublicVLAAdapter):
            raise TypeError("adapter must expose infer(observation=..., prompt=...)")
        prediction_horizon = _positive_int(
            prediction_horizon,
            name="prediction_horizon",
        )
        replan_steps = _positive_int(replan_steps, name="replan_steps")
        if replan_steps > prediction_horizon:
            raise ValueError("replan_steps cannot exceed prediction_horizon")
        if remaining_policy_steps is not None and not callable(remaining_policy_steps):
            raise TypeError("remaining_policy_steps must be callable when provided")
        if poison is not None and not callable(poison):
            raise TypeError("poison must be callable when provided")
        if close_on_fatal is not None and not callable(close_on_fatal):
            raise TypeError("close_on_fatal must be callable when provided")

        self._adapter = adapter
        self._prediction_horizon = prediction_horizon
        self._replan_steps = replan_steps
        self._remaining_policy_steps = remaining_policy_steps
        self._poison = poison
        self._close_on_fatal = close_on_fatal
        self._fatal: BaseException | None = None
        self._fatal_lock = threading.Lock()
        self._inference_lock = threading.Lock()
        self._evidence: list[dict[str, Any]] = []

    @property
    def fatal_error(self) -> BaseException | None:
        return self._fatal

    @property
    def evidence(self) -> tuple[Mapping[str, Any], ...]:
        return tuple(deepcopy(item) for item in self._evidence)

    def predict(self, request: VLARequest) -> VLAResult:
        from alphaapollo.common.execution.tools.robotics.vla import VLARequest, VLAResult

        if not isinstance(request, VLARequest):
            raise TypeError("request must be a VLARequest")
        self._raise_if_fatal()
        if not self._inference_lock.acquire(blocking=False):
            raise RuntimeError("AgenticVLAProvider supports one inference at a time")
        try:
            self._raise_if_fatal()
            evidence_count = len(self._evidence)
            try:
                result = self._infer_with_timeout(request)
                if not isinstance(result, VLAResult):
                    raise TypeError("adapter.infer() must return VLAResult")
                if len(result.actions) != self._prediction_horizon:
                    raise ValueError(
                        "adapter native action chunk does not match prediction_horizon: "
                        f"expected {self._prediction_horizon}, got {len(result.actions)}"
                    )
                remaining = (
                    None
                    if self._remaining_policy_steps is None
                    else _positive_int(
                        self._remaining_policy_steps(),
                        name="remaining_policy_steps()",
                    )
                )
                exposed_count = min(
                    self._replan_steps,
                    request.max_actions,
                    remaining if remaining is not None else self._replan_steps,
                )
                evidence = {
                    "schema_version": 1,
                    "status": "success",
                    "provider": result.provider,
                    "model": result.model,
                    "native_action_count": len(result.actions),
                    "exposed_action_count": exposed_count,
                    "request_max_actions": request.max_actions,
                    "timeout_s": request.timeout_s,
                    "metadata": dict(result.metadata),
                }
                if remaining is not None:
                    evidence["remaining_policy_steps"] = remaining
                require_json_value(evidence, path="$.agentic_vla_evidence")
                self._evidence.append(deepcopy(evidence))
                replanning = {
                    "prediction_horizon": self._prediction_horizon,
                    "replan_steps": self._replan_steps,
                    "request_max_actions": request.max_actions,
                    "native_action_count": len(result.actions),
                    "exposed_action_count": exposed_count,
                }
                if remaining is not None:
                    replanning["remaining_policy_steps"] = remaining
                metadata = {
                    "native": dict(result.metadata),
                    "replanning": replanning,
                }
                return VLAResult(
                    actions=result.actions[:exposed_count],
                    provider=result.provider,
                    model=result.model,
                    metadata=metadata,
                )
            except Exception as exc:
                if len(self._evidence) == evidence_count:
                    failure_evidence = {
                        "schema_version": 1,
                        "status": "failed",
                        "request_max_actions": request.max_actions,
                        "timeout_s": request.timeout_s,
                        "error": {
                            "type": type(exc).__name__,
                            "message": str(exc),
                        },
                    }
                    require_json_value(
                        failure_evidence,
                        path="$.agentic_vla_failure_evidence",
                    )
                    self._evidence.append(deepcopy(failure_evidence))
                self._latch_fatal(exc)
                raise
        finally:
            self._inference_lock.release()

    def close(self) -> None:
        """Detach-only: the run-scoped adapter/policy has a different owner."""

        return None

    def _infer_with_timeout(self, request: VLARequest) -> VLAResult:
        timeout = request.timeout_s
        if timeout is None:
            return self._adapter.infer(
                observation=request.observation,
                prompt=request.instruction,
            )
        if (
            isinstance(timeout, bool)
            or not isinstance(timeout, (int, float))
            or not math.isfinite(timeout)
            or timeout <= 0
        ):
            raise ValueError("request timeout_s must be finite and positive")

        result: list[VLAResult] = []
        errors: list[BaseException] = []

        def infer() -> None:
            try:
                result.append(
                    self._adapter.infer(
                        observation=request.observation,
                        prompt=request.instruction,
                    )
                )
            except BaseException as exc:  # surfaced on the caller thread
                errors.append(exc)

        worker = threading.Thread(
            target=infer,
            daemon=True,
            name="agentic-vla-inference",
        )
        worker.start()
        worker.join(float(timeout))
        if worker.is_alive():
            raise TimeoutError(
                f"Agentic VLA inference exceeded {float(timeout):g}s; no retry is allowed"
            )
        if errors:
            raise errors[0]
        if len(result) != 1:
            raise RuntimeError("Agentic VLA inference returned no result")
        return result[0]

    def _raise_if_fatal(self) -> None:
        if self._fatal is not None:
            raise RuntimeError("AgenticVLAProvider is permanently fatal") from self._fatal

    def _latch_fatal(self, error: BaseException) -> None:
        with self._fatal_lock:
            if self._fatal is not None:
                return
            self._fatal = error
        if self._poison is not None:
            try:
                self._poison(error)
            except BaseException:
                pass
        if self._close_on_fatal is not None:
            close = self._close_on_fatal

            def close_after_fatal() -> None:
                try:
                    close()
                except BaseException:
                    pass

            threading.Thread(
                target=close_after_fatal,
                daemon=True,
                name="agentic-vla-fatal-close",
            ).start()
