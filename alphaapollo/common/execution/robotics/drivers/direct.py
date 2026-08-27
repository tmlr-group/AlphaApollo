# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Decision-only Direct driver for a public LIBERO OpenPI adapter."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, runtime_checkable

from alphaapollo.common.execution.robotics.evaluation_episode import (
    DriverDecision,
    DriverRequest,
)
from alphaapollo.common.execution.robotics.schemas import PublicRobotObservation

if TYPE_CHECKING:
    from alphaapollo.common.execution.tools.robotics.vla import VLAResult

__all__ = ["DirectEvaluationDriver"]


@runtime_checkable
class _PublicVLAAdapter(Protocol):
    def infer(
        self,
        *,
        observation: PublicRobotObservation,
        prompt: str,
    ) -> VLAResult: ...


class DirectEvaluationDriver:
    """Map one evaluator request to one complete native action chunk.

    The driver never receives or executes a Backend.  Replanning and action
    slicing remain evaluator-owned: the injected adapter returns its complete
    native chunk and the resulting :class:`DriverDecision` preserves it.
    """

    def __init__(self, adapter: _PublicVLAAdapter) -> None:
        if not isinstance(adapter, _PublicVLAAdapter):
            raise TypeError("adapter must expose infer(observation=..., prompt=...)")
        self._adapter = adapter

    def decide(self, request: DriverRequest) -> DriverDecision:
        from alphaapollo.common.execution.tools.robotics.vla import VLAResult

        if not isinstance(request, DriverRequest):
            raise TypeError("request must be a DriverRequest")
        result = self._adapter.infer(
            observation=request.observation,
            prompt=request.instruction,
        )
        if not isinstance(result, VLAResult):
            raise TypeError("adapter.infer() must return VLAResult")
        if len(result.actions) != request.prediction_horizon:
            raise ValueError(
                "adapter native action chunk does not match prediction_horizon: "
                f"expected {request.prediction_horizon}, got {len(result.actions)}"
            )
        evidence = {
            "schema_version": 1,
            "driver": "direct",
            "vla": {
                "provider": result.provider,
                "model": result.model,
                "native_action_count": len(result.actions),
                "metadata": dict(result.metadata),
            },
        }
        return DriverDecision(
            actions=result.actions,
            usage={"vla_inference_calls": 1},
            evidence=evidence,
        )

    def close(self) -> None:
        """Do not close the adapter's run-scoped policy from a Driver view."""

        return None
