# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.


"""The typed STOP boundary an evaluation Agent terminates through."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import replace
from typing import Any

from alphaapollo.domains.robotics.environment import RobotEnvironment
from alphaapollo.tool_execution.environments import (
    BaseEnvironment,
    EnvironmentContext,
    EnvironmentInitResult,
    EnvironmentTransition,
)


class _EvaluationFinishEnvironment(BaseEnvironment[str, Any]):
    """Give robotics evaluation an explicit STOP boundary.

    Common's :class:`RobotEnvironment` deliberately treats ``finish`` as an
    advisory claim so it cannot fabricate task success.  Evaluation has the
    stricter method contract that an accepted ``finish`` call stops reasoning
    immediately.  This adapter preserves the Backend-derived success oracle
    while projecting that accepted claim as a terminal failed transition.
    """

    def __init__(
        self, environment: RobotEnvironment, *, episode_task_id: str | None = None
    ) -> None:
        if not isinstance(environment, RobotEnvironment):
            raise TypeError("environment must be a RobotEnvironment")
        self._environment = environment
        self._episode_task_id = episode_task_id

    def tool_specs(self) -> tuple[Any, ...]:
        return self._environment.tool_specs()

    def init(self, context: EnvironmentContext) -> EnvironmentInitResult:
        if self._episode_task_id is not None:
            # Workflow invocation IDs identify reasoning work; the Environment
            # remains bound to the benchmark task throughout that invocation.
            context = replace(context, task_id=self._episode_task_id)
        return self._environment.init(context)

    def step(self, action: Any) -> EnvironmentTransition:
        transition = self._environment.step(action)
        if transition.done or _accepted_finish_request(transition) is None:
            return transition

        self._environment.terminate("finish")
        payload = deepcopy(transition.metadata["observation"])
        payload.update(
            environment_terminated=True,
            environment_success=None,
            next_action_required=False,
        )
        metadata = deepcopy(transition.metadata)
        metadata["observation"] = payload
        metadata["termination_reason"] = "finish"
        session = self._environment.session
        if session is not None:
            metadata["session"] = session.snapshot()
        return EnvironmentTransition(
            # The Environment owns the model-visible text: an opt-in toolset
            # projects this terminal turn exactly like every other turn.
            observation=self._environment.format_turn(payload),
            reward=transition.reward,
            done=True,
            success=False,
            response_format_valid=transition.response_format_valid,
            env_action_valid=transition.env_action_valid,
            termination_reason="finish",
            metadata=metadata,
        )

    def reject_tool_call(self, action: Any) -> EnvironmentTransition:
        # A rejected finish must not become an accepted stop claim.
        return self._environment.reject_tool_call(action)

    @property
    def records_compaction_summary(self) -> bool:
        return getattr(self._environment, "records_compaction_summary", False) is True

    @property
    def compaction_guide(self) -> str | None:
        return getattr(self._environment, "compaction_guide", None)

    def record_compaction_summary(self, summary: str) -> bool:
        return self._environment.record_compaction_summary(summary)

    def project_termination_reason(self, reason: str) -> str:
        return self._environment.project_termination_reason(reason)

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


def _accepted_finish_request(transition: EnvironmentTransition) -> Mapping[str, Any] | None:
    """Recognize only a finish call that Common already parsed and validated."""

    if not transition.response_format_valid or not transition.env_action_valid:
        return None
    metadata = transition.metadata
    # An accepted advisory claim has a canonical request and no execution
    # outcome. Display feedback may change without changing this decision.
    if "tool_error" in metadata or "tool_response" in metadata:
        return None
    request = metadata.get("tool_request")
    if isinstance(request, Mapping) and request.get("tool_id") == "finish":
        return request
    return None
