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

"""AlphaApolloAgentRuntime batch/async scheduling and lifecycle orchestration."""

from __future__ import annotations

import asyncio
import copy
import os
import threading
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from alphacore.generation.base import SamplingOptions

from alphaapollo.reasoning.agents._alphaapollo_agent_runtime.contracts import (
    EnvironmentProjector,
    _EnvironmentBatch,
    _GenerationBatch,
    _require_finite_number,
    _require_projector,
)
from alphaapollo.reasoning.agents._alphaapollo_agent_runtime.environment_batch import (
    make_environment_batch,
    projector_for,
)
from alphaapollo.reasoning.agents._alphaapollo_agent_runtime.generation import (
    _validate_generation_responses,
    build_auxiliary_request,
    build_slot_request,
)
from alphaapollo.reasoning.agents._alphaapollo_agent_runtime.observations import (
    _index_tool_schemas,
    validate_task_tool_grants,
)
from alphaapollo.reasoning.agents._alphaapollo_agent_runtime.turns import run_batch_rounds
from alphaapollo.reasoning.agents.agent_runtime import AgentResult, AgentRuntime, AgentTask
from alphaapollo.reasoning.agents.events import RuntimeObserver, RuntimeStage, RuntimeStageEvent
from alphaapollo.reasoning.agents.native_scheduling import NativeSchedulingOptions
from alphaapollo.reasoning.agents.trajectory_slot import _TrajectorySlot
from alphaapollo.reasoning.model_call_clock import model_call


def _validate_runtime_init(
    *,
    backend: Any,
    model: str,
    environment_factory: Callable[[AgentTask], Any] | None,
    environment_batch_factory: Callable[[Sequence[AgentTask]], Any] | None,
    environment_projector: EnvironmentProjector | None,
    temperature: float,
    max_tokens: int,
    top_p: float,
    max_turns: int,
    seed: int | None,
    tools: Sequence[Mapping[str, Any]],
    tool_choice: str | None,
    provider_options: Mapping[str, Any] | None,
    image_history_messages: int | None,
    observer: RuntimeObserver | None,
    event_observer: Callable[[dict], None] | None,
) -> None:
    if not isinstance(model, str) or not model.strip():
        raise ValueError("model must be non-empty")
    _require_finite_number(temperature, name="temperature")
    _require_finite_number(top_p, name="top_p")
    if float(temperature) < 0:
        raise ValueError("temperature must be non-negative")
    if not 0.0 < float(top_p) <= 1.0:
        raise ValueError("top_p must be in (0, 1]")
    if isinstance(max_turns, bool) or not isinstance(max_turns, int) or max_turns < 1:
        raise ValueError("max_turns must be at least one")
    if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1:
        raise ValueError("max_tokens must be positive")
    if image_history_messages is not None and (
        isinstance(image_history_messages, bool)
        or not isinstance(image_history_messages, int)
        or image_history_messages < 1
    ):
        raise ValueError("image_history_messages must be a positive integer when provided")
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
        raise TypeError("seed must be an integer when provided")
    if isinstance(tools, (str, bytes)) or not isinstance(tools, Sequence):
        raise TypeError("tools must be a sequence of mappings")
    if any(not isinstance(tool, Mapping) for tool in tools):
        raise TypeError("tools must contain mappings")
    if tool_choice is not None and (not isinstance(tool_choice, str) or not tool_choice.strip()):
        raise ValueError("tool_choice must be non-empty when provided")
    if tool_choice is not None and not tools:
        raise ValueError("tool_choice requires at least one tool schema")
    if provider_options is not None and not isinstance(provider_options, Mapping):
        raise TypeError("provider_options must be a mapping")
    if environment_batch_factory is not None and environment_factory is not None:
        raise TypeError("pass a per-slot or batched Environment factory, not both")
    if environment_batch_factory is None and environment_factory is None:
        raise TypeError("an Environment factory is required")
    if not isinstance(backend, _GenerationBatch):
        raise TypeError("backend must expose generate_batch()")
    if observer is not None and not callable(observer):
        raise TypeError("observer must be callable when provided")
    if environment_projector is not None:
        _require_projector(environment_projector)
    if event_observer is not None and not callable(event_observer):
        raise TypeError("event_observer must be callable")


def _validate_scheduling_options(
    *,
    backend: Any,
    scheduling: NativeSchedulingOptions | None,
    generation_dispatcher: Any,
    environment_batch_factory: Callable[[Sequence[AgentTask]], Any] | None,
    environment_projector: EnvironmentProjector | None,
    execution_control: Any,
) -> NativeSchedulingOptions:
    resolved = NativeSchedulingOptions() if scheduling is None else scheduling
    if not isinstance(resolved, NativeSchedulingOptions):
        raise TypeError("scheduling must be NativeSchedulingOptions")
    if resolved.mode == "independent":
        from alphacore.generation.dispatch import GenerationDispatcher

        if not isinstance(generation_dispatcher, GenerationDispatcher):
            raise TypeError("independent scheduling requires GenerationDispatcher")
        bound = generation_dispatcher.backend
        if backend is not bound and not (
            getattr(backend, "dispatcher", None) is generation_dispatcher
            and getattr(backend, "backend", None) is bound
        ):
            raise ValueError("backend must be the injected dispatcher's bound facade")
        if environment_batch_factory is not None or environment_projector is not None:
            raise ValueError("independent scheduling requires per-slot Environment ownership")
        if execution_control is not None and not callable(
            getattr(execution_control, "add_callback", None)
        ):
            raise TypeError("independent scheduling requires a subscribable execution control")
    elif generation_dispatcher is not None:
        raise ValueError("generation_dispatcher requires independent scheduling")
    return resolved


class AlphaApolloAgentRuntime(AgentRuntime):
    """Run independent slots through batched Generation and Environment steps."""

    def __init__(
        self,
        backend: Any,
        *,
        model: str,
        environment_factory: Callable[[AgentTask], Any] | None = None,
        environment_batch_factory: Callable[[Sequence[AgentTask]], Any] | None = None,
        environment_projector: EnvironmentProjector | None = None,
        temperature: float = 0.6,
        max_tokens: int = 4096,
        top_p: float = 1.0,
        max_turns: int = 6,
        seed: int | None = None,
        tools: Sequence[Mapping[str, Any]] = (),
        tool_choice: str | None = None,
        provider_options: Mapping[str, Any] | None = None,
        image_history_messages: int | None = None,
        observer: RuntimeObserver | None = None,
        event_observer: Callable[[dict], None] | None = None,
        execution_control=None,
        scheduling: NativeSchedulingOptions | None = None,
        generation_dispatcher=None,
    ) -> None:
        _validate_runtime_init(
            backend=backend,
            model=model,
            environment_factory=environment_factory,
            environment_batch_factory=environment_batch_factory,
            environment_projector=environment_projector,
            temperature=temperature,
            max_tokens=max_tokens,
            top_p=top_p,
            max_turns=max_turns,
            seed=seed,
            tools=tools,
            tool_choice=tool_choice,
            provider_options=provider_options,
            image_history_messages=image_history_messages,
            observer=observer,
            event_observer=event_observer,
        )
        resolved_scheduling = _validate_scheduling_options(
            backend=backend,
            scheduling=scheduling,
            generation_dispatcher=generation_dispatcher,
            environment_batch_factory=environment_batch_factory,
            environment_projector=environment_projector,
            execution_control=execution_control,
        )
        self._scheduling = resolved_scheduling
        self._independent_pid = os.getpid()
        self._generation_dispatcher = generation_dispatcher
        self._rollout_lock = threading.Lock()
        self._rollout_session = None
        self._last_rollout_turns = ()

        self._generation: _GenerationBatch = backend
        self._model = model
        self._environment_batch_factory = environment_batch_factory
        self._environment_factory = environment_factory
        self._environment_projector = environment_projector
        self._sampling = SamplingOptions(
            temperature=float(temperature),
            max_tokens=max_tokens,
            top_p=float(top_p),
        )
        self._max_turns = max_turns
        self._image_history_messages = image_history_messages
        self._seed = seed
        tool_schemas = tuple(copy.deepcopy(dict(tool)) for tool in tools)
        self._tool_schemas_by_name = _index_tool_schemas(tool_schemas)
        self._tool_choice = tool_choice
        self._provider_options = copy.deepcopy(dict(provider_options or {}))
        self._observer = observer
        self._event_observer = event_observer
        self._execution_control = execution_control
        if seed is not None and "seed" not in self._provider_options:
            self._provider_options["seed"] = seed

    def run_batch(self, tasks: Sequence[AgentTask]) -> list[AgentResult]:
        if self._scheduling.mode == "independent":
            try:
                asyncio.get_running_loop()
            except RuntimeError:
                return asyncio.run(self.arun_batch(tasks))
            raise RuntimeError("Await arun_batch() for independent scheduling inside an event loop")
        return run_batch_rounds(self, tasks)

    async def arun_batch(self, tasks: Sequence[AgentTask]) -> list[AgentResult]:
        """Advance independent trajectories; generation stays on Core's owner loop."""

        if self._scheduling.mode != "independent":
            raise RuntimeError("arun_batch requires independent scheduling")
        from alphaapollo.reasoning.agents.independent_rollout import run_independent

        return await run_independent(self, tasks)

    @property
    def last_rollout_turns(self):
        """Immutable turn facts retained after an independent batch, including failure."""

        return self._last_rollout_turns

    def terminate(self, reason="workflow_shutdown"):
        if self._rollout_session is not None:
            if os.getpid() != self._independent_pid:
                raise RuntimeError("Create an independent Native runtime in each process")
            self._rollout_session.request_stop(reason)

    def close(self, timeout=1.0):
        """Wait boundedly for this runtime's independent environments; borrow generation."""

        if self._rollout_session is None:
            return None
        if os.getpid() != self._independent_pid:
            raise RuntimeError("Create an independent Native runtime in each process")
        from alphaapollo.reasoning.agents.native_scheduling import NativeCleanupError

        report = self._rollout_session.close(timeout)
        if not report.closed:
            raise NativeCleanupError(report)
        return report

    @property
    def cleanup_report(self):
        return None if self._rollout_session is None else self._rollout_session.report()

    def reconcile_environment_cleanup(self, proof):
        """Supply explicit external proof for a failed Environment close, never active work."""

        if os.getpid() != self._independent_pid:
            raise RuntimeError("Create an independent Native runtime in each process")
        if self._rollout_session is None:
            raise RuntimeError("No independent rollout owns an Environment cleanup")
        self._rollout_session.driver.reconcile_cleanup(proof)

    async def aclose(self, timeout=1.0):
        if self._rollout_session is None:
            return None
        from alphaapollo.reasoning.agents.native_scheduling import NativeCleanupError

        self.terminate()
        report = await self._rollout_session.wait_cleanup(timeout)
        if not report.closed:
            raise NativeCleanupError(report)
        return report

    def _emit_event(self, event):
        try:
            self._event_observer(event)
        except (Exception, asyncio.CancelledError):
            return

    def _observe(
        self,
        stage: RuntimeStage,
        tasks: Sequence[AgentTask],
        seconds: float,
    ) -> None:
        if self._observer is None:
            return
        try:
            self._observer(RuntimeStageEvent(stage=stage, tasks=tuple(tasks), seconds=seconds))
        except (Exception, asyncio.CancelledError):
            return

    def generate_auxiliary(
        self,
        *,
        request_id: str,
        system: str,
        prompt: str,
        response_format: Mapping[str, Any] | None = None,
    ) -> Any:
        """Run one controller-owned generation with this Runtime's model policy."""

        request = build_auxiliary_request(
            request_id=request_id,
            system=system,
            prompt=prompt,
            model=self._model,
            sampling=self._sampling,
            provider_options_template=self._provider_options,
            seed=self._seed,
            response_format=response_format,
        )
        with model_call():
            responses = list(self._generation.generate_batch((request,)))
        _validate_generation_responses((request,), responses)
        return responses[0]

    def _make_environment_batch(self, tasks: Sequence[AgentTask]) -> _EnvironmentBatch:
        return make_environment_batch(
            tasks,
            environment_batch_factory=self._environment_batch_factory,
            environment_factory=self._environment_factory,
            seed=self._seed,
            execution_control=self._execution_control,
        )

    def _projector_for(
        self, environment_batch: _EnvironmentBatch, slot_index: int
    ) -> EnvironmentProjector:
        return projector_for(
            environment_batch,
            slot_index,
            environment_projector=self._environment_projector,
        )

    def _request_for(
        self,
        slot: _TrajectorySlot,
        *,
        answer_only=False,
        environment_batch=None,
        episode_schemas=None,
    ) -> Any:
        return build_slot_request(
            slot,
            default_model=self._model,
            sampling=self._sampling,
            tool_schemas_by_name=self._tool_schemas_by_name,
            tool_choice=self._tool_choice,
            provider_options_template=self._provider_options,
            seed=self._seed,
            image_history_messages=self._image_history_messages,
            execution_control=self._execution_control,
            projector_for=self._projector_for,
            answer_only=answer_only,
            environment_batch=environment_batch,
            episode_schemas=episode_schemas,
        )

    def _validate_task_tool_grants(self, tasks: Sequence[AgentTask]) -> None:
        validate_task_tool_grants(tasks, self._tool_schemas_by_name)
