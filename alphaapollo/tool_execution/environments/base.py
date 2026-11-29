# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Legacy lifecycle names and Apollo's model-facing Runtime adapter.

Lifecycle records are exact Core aliases; policy and model projection stay here.
"""

from __future__ import annotations

import copy
from typing import Any

from alphacore.environments.lifecycle import (
    ActType as ActType,
)
from alphacore.environments.lifecycle import (
    BaseEnvironment as BaseEnvironment,
)
from alphacore.environments.lifecycle import (
    Env as Env,
)
from alphacore.environments.lifecycle import (
    EnvironmentContext as EnvironmentContext,
)
from alphacore.environments.lifecycle import (
    EnvironmentInitResult as EnvironmentInitResult,
)
from alphacore.environments.lifecycle import (
    EnvironmentLifecycleError as EnvironmentLifecycleError,
)
from alphacore.environments.lifecycle import (
    EnvironmentObservation as EnvironmentObservation,
)
from alphacore.environments.lifecycle import (
    EnvironmentSession as EnvironmentSession,
)
from alphacore.environments.lifecycle import (
    EnvironmentState as EnvironmentState,
)
from alphacore.environments.lifecycle import (
    EnvironmentTransition as EnvironmentTransition,
)
from alphacore.environments.lifecycle import (
    EnvStepOutput as EnvStepOutput,
)
from alphacore.environments.lifecycle import (
    ObsType as ObsType,
)


class EnvironmentCleanupPending(RuntimeError):
    """Environment teardown can resume on its owning thread after settlement."""

    def __init__(self, handles):
        self.handles = tuple(handles)
        super().__init__("Environment cleanup is waiting for tool settlement")

    def finish(self, close):
        for handle in self.handles:
            handle.settlement_blocking()
        close()


class EnvironmentRuntimeError(RuntimeError):
    """A terminal Environment failure that must not be scored as a final answer."""

    def __init__(self, termination_reason: str) -> None:
        self.termination_reason = termination_reason
        super().__init__(f"environment terminated with failure: {termination_reason}")


class RuntimeEnvironmentAdapter(Env[str, str]):
    """Bind episode identity to the MVP Runtime's ``init(system, prompt)`` seam.

    The adapter contains no task termination policy. A concrete Environment
    interprets the model action and decides whether the episode is complete.
    """

    def __init__(
        self,
        environment: BaseEnvironment[Any, str],
        *,
        session_id: str,
        actor: str,
        task_id: str | None = None,
        branch_id: str = "main",
        round_index: int = 0,
        seed: int | None = None,
        workspace_snapshot_ref: str | None = None,
        task_payload: dict[str, Any] | None = None,
        environment_config: dict[str, Any] | None = None,
        episode_context: dict[str, Any] | None = None,
    ) -> None:
        if not isinstance(environment, BaseEnvironment):
            raise TypeError("runtime adapter requires BaseEnvironment")
        self._environment = environment
        self._identity = {
            "session_id": session_id,
            "actor": actor,
            "task_id": task_id,
            "branch_id": branch_id,
            "round_index": round_index,
            "seed": seed,
        }
        self._workspace_snapshot_ref = workspace_snapshot_ref
        self._task_payload = copy.deepcopy(task_payload or {})
        self._environment_config = copy.deepcopy(environment_config or {})
        self._episode_context = copy.deepcopy(episode_context or {})

    @property
    def environment(self) -> BaseEnvironment[Any, str]:
        return self._environment

    def init(self, system: str, prompt: str) -> tuple[str, dict[str, Any]]:
        if not isinstance(system, str) or not isinstance(prompt, str):
            raise TypeError("system and prompt must be strings")
        metadata = copy.deepcopy(self._episode_context)
        if self._workspace_snapshot_ref is not None:
            metadata["workspace_snapshot_ref"] = self._workspace_snapshot_ref
        result = self._environment.init(
            EnvironmentContext(
                **self._identity,
                system_prompt=system,
                user_prompt=prompt,
                task_payload=self._task_payload,
                environment_config=self._environment_config,
                metadata=metadata,
            )
        )
        return str(result.observation), copy.deepcopy(result.metadata)

    def step(self, action: str) -> EnvStepOutput:
        transition = self._environment.step(action)
        if not isinstance(transition, EnvironmentTransition):
            raise TypeError("BaseEnvironment.step() must return EnvironmentTransition")
        if transition.done and transition.termination_reason == "internal_error":
            raise EnvironmentRuntimeError(transition.termination_reason)
        result = transition.to_legacy_output()
        if transition.done and transition.termination_reason == "model_output":
            # AgentRuntime already retains the raw model output as final_text.
            result["observations"] = ""
        return result

    def close(self) -> None:
        self._environment.close()

    def terminate(self, reason: str) -> None:
        self._environment.terminate(reason)
