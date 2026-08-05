# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Reasoning-independent adapter for the AlphaApollo AgentRuntime Env contract."""

from __future__ import annotations

import copy
from typing import Any

from alphaapollo.common.environment.agent_environment import AgentEnvironment
from alphaapollo.common.environment.base import Env, EnvStepOutput
from alphaapollo.common.environment.state import EnvironmentLifecycleError


class AgentRuntimeEnvironmentAdapter(Env[str, str]):
    """Bind resolved episode identity to the runtime's ``init(system, prompt)``.

    AgentRuntime owns task/config resolution. It constructs this adapter with an
    already-composed Environment plus resolved identity and then uses only the
    legacy positional Env surface. Non-final Environment termination fails loud
    so a tool call can never be reported as the agent's final answer.
    """

    def __init__(
        self,
        environment: AgentEnvironment,
        *,
        session_id: str,
        actor: str,
        branch_id: str = "main",
        round_index: int = 0,
        workspace_snapshot_ref: str | None = None,
        episode_context: dict[str, Any] | None = None,
    ) -> None:
        if not isinstance(environment, AgentEnvironment):
            raise TypeError("runtime adapter requires AgentEnvironment")
        if episode_context is not None and not isinstance(episode_context, dict):
            raise TypeError("episode_context must be a dict when provided")
        self._environment = environment
        self._session_id = session_id
        self._actor = actor
        self._branch_id = branch_id
        self._round_index = round_index
        self._workspace_snapshot_ref = workspace_snapshot_ref
        self._episode_context = copy.deepcopy(episode_context or {})

    @property
    def environment(self) -> AgentEnvironment:
        return self._environment

    def init(self, system: str, prompt: str) -> tuple[str, dict[str, Any]]:
        if not isinstance(system, str) or not isinstance(prompt, str):
            raise TypeError("system and prompt must be strings")
        episode_context = copy.deepcopy(self._episode_context)
        episode_context["system_prompt"] = system
        return self._environment.init(
            session_id=self._session_id,
            actor=self._actor,
            branch_id=self._branch_id,
            round_index=self._round_index,
            initial_observation=prompt,
            workspace_snapshot_ref=self._workspace_snapshot_ref,
            episode_context=episode_context,
        )

    def step(self, action: str) -> EnvStepOutput:
        result = self._environment.step(action)
        if result["done"]:
            session = self._environment.session
            reason = session.termination_reason if session is not None else None
            if reason != "model_output":
                raise EnvironmentLifecycleError(
                    f"environment terminated before a model final output: {reason or 'unknown'}"
                )
            # AgentRuntime already retains the raw model output as final_text.
            # Returning it again as an observation would duplicate the final turn.
            result = {**result, "observations": ""}
        return result

    def close(self) -> None:
        self._environment.close()

    def terminate(self, reason: str) -> None:
        """Persist a runtime-owned terminal reason before cleanup closes the episode."""

        self._environment.terminate(reason)


__all__ = ["AgentRuntimeEnvironmentAdapter"]
