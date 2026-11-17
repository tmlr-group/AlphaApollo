# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.


"""Episode-scoped VLA inference with timeout and fatal quarantine."""

from __future__ import annotations

import math
import threading
from collections.abc import Callable, Mapping
from contextvars import copy_context
from copy import deepcopy
from typing import TYPE_CHECKING, Any

from alphacore.artifacts.schemas import require_json_value
from alphacore.generation.vla.base import PublicVLAAdapter

from alphaapollo.domains.robotics.runtime import RobotActionLayout

if TYPE_CHECKING:
    from alphaapollo.domains.robotics.tools.vla import (
        VLARequest,
        VLAResult,
    )
from alphaapollo.domains.robotics.planning.methods._agentic.outcome import _positive_int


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
        adapter: PublicVLAAdapter,
        prediction_horizon: int,
        replan_steps: int,
        fixed_native_instruction: str | None = None,
        remaining_policy_steps: Callable[[], int] | None = None,
        poison: Callable[[BaseException], None] | None = None,
        close_on_fatal: Callable[[], None] | None = None,
    ) -> None:
        if not isinstance(adapter, PublicVLAAdapter):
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
        self._fixed_native_instruction = fixed_native_instruction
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
    def action_layout(self) -> RobotActionLayout | None:
        """Forward the optional adapter requirement to the common tool builder."""

        layout = getattr(self._adapter, "action_layout", None)
        if layout is not None and not isinstance(layout, RobotActionLayout):
            raise TypeError("adapter action_layout must be RobotActionLayout")
        return layout

    @property
    def evidence(self) -> tuple[Mapping[str, Any], ...]:
        return tuple(deepcopy(item) for item in self._evidence)

    def predict(self, request: VLARequest) -> VLAResult:
        from alphaapollo.domains.robotics.tools.vla import (
            PolicyPredictionError,
            VLARequest,
            VLAResult,
        )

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
                if not (
                    len(result.actions) == self._prediction_horizon
                    or (
                        getattr(self._adapter, "allows_partial_chunks", False) is True
                        and 0 < len(result.actions) < self._prediction_horizon
                    )
                ):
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
                    len(result.actions),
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
                if not isinstance(exc, PolicyPredictionError):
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
                prompt=self._fixed_native_instruction or request.instruction,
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
                        prompt=self._fixed_native_instruction or request.instruction,
                    )
                )
            except BaseException as exc:  # surfaced on the caller thread
                errors.append(exc)

        captured_context = copy_context()
        worker = threading.Thread(
            target=lambda: captured_context.run(infer),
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
