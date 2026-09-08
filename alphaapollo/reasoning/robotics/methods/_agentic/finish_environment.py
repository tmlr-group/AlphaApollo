# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.


"""The typed STOP boundary an evaluation Agent terminates through."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from typing import TYPE_CHECKING, Any

from alphaapollo.common.environment import (
    BaseEnvironment,
    EnvironmentContext,
    EnvironmentInitResult,
    EnvironmentTransition,
)
from alphaapollo.common.environment.robotics import RobotEnvironment
from alphaapollo.common.environment.robotics.projection import format_observation

if TYPE_CHECKING:
    pass


class _EvaluationFinishEnvironment(BaseEnvironment[str, Any]):
    """Give robotics evaluation an explicit STOP boundary.

    Common's :class:`RobotEnvironment` deliberately treats ``finish`` as an
    advisory claim so it cannot fabricate task success.  Evaluation has the
    stricter method contract that an accepted ``finish`` call stops reasoning
    immediately.  This adapter preserves the Backend-derived success oracle
    while projecting that accepted claim as a terminal failed transition.
    """

    def __init__(self, environment: RobotEnvironment) -> None:
        if not isinstance(environment, RobotEnvironment):
            raise TypeError("environment must be a RobotEnvironment")
        self._environment = environment

    def tool_specs(self) -> tuple[Any, ...]:
        return self._environment.tool_specs()

    def init(self, context: EnvironmentContext) -> EnvironmentInitResult:
        return self._environment.init(context)

    def step(self, action: Any) -> EnvironmentTransition:
        transition = self._environment.step(action)
        if transition.done or not _is_advisory_finish(transition):
            return transition

        self._environment.terminate("finish")
        payload = deepcopy(transition.metadata["observation"])
        payload.update(
            environment_terminated=True,
            environment_success=False,
            next_action_required=False,
        )
        metadata = deepcopy(transition.metadata)
        metadata["observation"] = payload
        metadata["termination_reason"] = "finish"
        session = self._environment.session
        if session is not None:
            metadata["session"] = session.snapshot()
        return EnvironmentTransition(
            observation=format_observation(payload),
            reward=transition.reward,
            done=True,
            success=False,
            response_format_valid=transition.response_format_valid,
            env_action_valid=transition.env_action_valid,
            termination_reason="finish",
            metadata=metadata,
        )

    def project_response(self, response: object) -> Any:
        return self._environment.project_response(response)

    def continuation_messages(
        self,
        response: object,
        transition: object,
    ) -> tuple[Mapping[str, Any], ...]:
        return self._environment.continuation_messages(response, transition)

    def terminate(self, reason: str) -> None:
        self._environment.terminate(reason)

    def close(self) -> None:
        self._environment.close()


def _is_advisory_finish(transition: EnvironmentTransition) -> bool:
    """Recognize only a finish call that Common already parsed and validated."""

    payload = transition.metadata.get("observation")
    if not isinstance(payload, Mapping):
        return False
    tool = payload.get("tool")
    return (
        isinstance(tool, Mapping)
        and tool.get("tool_id") == "finish"
        and tool.get("advisory") is True
    )
