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

"""Session invocation, initial prompt preparation, and post-termination stopping."""

from __future__ import annotations

import inspect
import threading
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from alphaapollo.reasoning.agents._external_agent_runtime.contracts import (
    ExternalAgentSession,
    ExternalRunOutcome,
)
from alphaapollo.reasoning.agents.agent_runtime import AgentTask
from alphaapollo.reasoning.agents.environment_episode import (
    EnvironmentEpisode,
    EnvironmentEpisodeOptions,
)
from alphaapollo.records.trajectory.recorder import ensure_safe_environment_input


class _PostTerminationStop:
    """Arm one per-run cancellation Event after a bounded grace period."""

    def __init__(self, grace_s: float) -> None:
        self.event = threading.Event()
        self._grace_s = grace_s
        self._lock = threading.Lock()
        self._armed = False
        self._closed = False
        self._timer: threading.Timer | None = None

    def arm(self, reason: str) -> None:
        """Schedule cancellation once; the Environment reason stays elsewhere."""

        del reason
        with self._lock:
            if self._armed or self._closed:
                return
            self._armed = True
            if self._grace_s == 0:
                self.event.set()
                return
            timer = threading.Timer(self._grace_s, self.event.set)
            timer.daemon = True
            self._timer = timer
            try:
                timer.start()
            except BaseException:
                # A failed Timer must not silently remove the only bound on a
                # billable external process. Stop immediately and surface the
                # callback failure through RuntimeEnvironmentSocket.errors.
                self._timer = None
                self.event.set()
                raise

    def close(self) -> None:
        """Prevent a late socket callback or timer from outliving the run."""

        with self._lock:
            self._closed = True
            timer = self._timer
            self._timer = None
        if timer is not None:
            timer.cancel()
            timer.join()


def _accepts_keyword(run: Callable[..., Any], name: str) -> bool:
    """Respect the actual override's signature before supplying optional state."""

    try:
        parameters = inspect.signature(run).parameters
    except (TypeError, ValueError):
        return False
    if any(parameter.kind is inspect.Parameter.VAR_KEYWORD for parameter in parameters.values()):
        return True
    parameter = parameters.get(name)
    return parameter is not None and parameter.kind in {
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
        inspect.Parameter.KEYWORD_ONLY,
    }


def _run_external_session(
    session: ExternalAgentSession,
    task: AgentTask,
    *,
    workspace: Path,
    cancel: threading.Event | None,
) -> ExternalRunOutcome:
    """Bind per-invocation episode state and supported cancellation to the session."""

    run = session.run
    kwargs: dict[str, Any] = {"workspace": workspace}
    options = getattr(session, "episode_options", None)
    if options is not None and _accepts_keyword(run, "episode"):
        if not isinstance(options, EnvironmentEpisodeOptions):
            raise TypeError("session.episode_options must be EnvironmentEpisodeOptions")
        kwargs["episode"] = EnvironmentEpisode(workspace, task.tools, options)
    if cancel is not None and _accepts_keyword(run, "cancel"):
        kwargs["cancel"] = cancel
    return run(task, **kwargs)


def _external_initial_prompt(
    session: ExternalAgentSession,
    observation: Any,
    *,
    prompt: str,
    workspace: Path,
    memory_context: object = None,
    environment_metadata: Mapping[str, Any] | None = None,
) -> str:
    """Project one Environment-owned initial observation for an external CLI.

    Text remains the universal session contract. A session that can carry richer
    model content may expose ``prepare_initial_observation``; it owns the
    transport-specific attachment mechanism and returns the text submitted to
    its CLI. Unsupported rich content fails before the external process starts
    instead of silently dropping images.
    """

    # Recall belongs to the agent, not the Environment that authored this observation.
    if isinstance(memory_context, str) and memory_context.strip():
        if isinstance(observation, str):
            observation = f"{observation}\n\n{memory_context}"
        elif isinstance(observation, Sequence) and not isinstance(observation, (str, bytes)):
            observation = [*observation, {"type": "text", "text": memory_context}]
        else:
            raise TypeError(
                "cannot attach agent memory context to an environment "
                f"observation of type {type(observation).__name__}"
            )
    # Match the Environment contract: this value has already been selected as
    # model input, so ordinary free-form phrases inside it are not structural
    # evidence of evaluator-only data.  Wrapping it also keeps this second gate
    # aligned with DefaultEnvironment and RobotEnvironment.
    ensure_safe_environment_input({"model_input": {"role": "environment", "content": observation}})
    prepare = getattr(session, "prepare_initial_observation", None)
    accepts_metadata = (
        callable(prepare)
        and _accepts_keyword(prepare, "environment_metadata")
        and "environment_metadata" in inspect.signature(prepare).parameters
    )
    if isinstance(observation, str) and not accepts_metadata:
        return observation
    if not callable(prepare):
        raise TypeError(
            f"{type(session).__name__} does not support a non-text Environment initial observation"
        )
    prepared = prepare(
        observation,
        prompt=prompt,
        workspace=workspace,
        **({"environment_metadata": environment_metadata} if accepts_metadata else {}),
    )
    if not isinstance(prepared, str):
        raise TypeError("prepare_initial_observation must return a string prompt")
    return prepared
