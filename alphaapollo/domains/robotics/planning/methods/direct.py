# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Decision-only Direct evaluation method for a public LIBERO OpenPI adapter."""

from __future__ import annotations

from alphacore.environments.robotics.protocol import (
    require_action_capabilities,
    vla_action_requirements,
)
from alphacore.environments.robotics.schemas import RobotActionRequirements
from alphacore.generation.vla.base import PublicVLAAdapter

from alphaapollo.domains.robotics.planning.controller import (
    DriverDecision,
    DriverRequest,
)
from alphaapollo.domains.robotics.runtime import RobotActionCapabilities

__all__ = ["DirectEvaluationMethod"]


class DirectEvaluationMethod:
    """Map one evaluator request to one complete native action chunk.

    The method never receives or executes a Backend.  Replanning and action
    slicing remain evaluator-owned: the injected adapter returns its complete
    native chunk and the resulting :class:`DriverDecision` preserves it.
    """

    def __init__(self, adapter: PublicVLAAdapter) -> None:
        if not isinstance(adapter, PublicVLAAdapter):
            raise TypeError("adapter must expose infer(observation=..., prompt=...)")
        self._adapter = adapter
        self._action_requirements = vla_action_requirements(
            adapter,
            source="Direct VLA adapter",
        )

    @property
    def action_requirements(self) -> RobotActionRequirements:
        return self._action_requirements

    def validate_action_capabilities(
        self,
        capabilities: RobotActionCapabilities | None,
    ) -> None:
        """Use the same matcher as tool execution before Direct requests inference."""

        require_action_capabilities(self._action_requirements, capabilities)

    def decide(self, request: DriverRequest) -> DriverDecision:
        if not isinstance(request, DriverRequest):
            raise TypeError("request must be a DriverRequest")
        result = self._adapter.infer(
            observation=request.observation,
            prompt=request.instruction,
        )
        return self._decision(request, result)

    def iter_decide(self, request: DriverRequest):
        """Let the harness connection perform inference between projection and validation."""
        if not isinstance(request, DriverRequest):
            raise TypeError("request must be a DriverRequest")
        result = yield from self._adapter.iter_infer(
            observation=request.observation, prompt=request.instruction
        )
        return self._decision(request, result)

    @staticmethod
    def _decision(request, result):
        from alphaapollo.domains.robotics.tools.vla import VLAResult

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
