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

"""Thread-affine per-slot Environment batch adapter and projector lookup."""

from __future__ import annotations

import concurrent.futures
from collections.abc import Callable, Sequence
from typing import Any

from alphaapollo.reasoning.agents._alphaapollo_agent_runtime.contracts import (
    EnvironmentProjector,
    _close_best_effort,
    _EnvironmentBatch,
    _EnvironmentProjectionSource,
    _require_projector,
)
from alphaapollo.reasoning.agents.agent_runtime import AgentTask
from alphaapollo.reasoning.agents.environment_lifecycle import (
    invoke_environment_init,
    normalize_environment_init,
)
from alphaapollo.tool_execution.environments.base import EnvironmentCleanupPending


class _PerSlotEnvironmentBatch:
    """Lift homogeneous single-episode Environments to an active-mask batch."""

    def __init__(
        self,
        tasks: Sequence[AgentTask],
        factory: Callable[[AgentTask], Any],
        *,
        seed: int | None,
        execution_control=None,
    ) -> None:
        self._tasks = tuple(tasks)
        self._environments: list[Any] = [None] * len(tasks)
        self._initialized = [False] * len(tasks)
        self._seed = seed
        self._execution_control = execution_control
        # One single-worker executor per slot, and the Environment is built on
        # the worker that will drive it. A slot's Environment may own resources
        # that are legal only on the thread that created them -- an offscreen
        # GL context is the case this batch actually meets: MuJoCo under OSMesa
        # binds the context to the creating thread, and rendering from another
        # one silently returns a partially written buffer instead of failing.
        # A shared pool broke that two ways at once: the Environment was built
        # on the caller's thread and stepped on a worker, and with more than one
        # task consecutive steps of one Environment could land on different
        # workers. Per-slot affinity fixes both and keeps slots concurrent.
        self._executors: list[concurrent.futures.ThreadPoolExecutor] = []
        try:
            self._executors = [
                concurrent.futures.ThreadPoolExecutor(
                    max_workers=1,
                    thread_name_prefix=f"alphaapollo-environment-{index}",
                )
                for index in range(len(tasks))
            ]
            creations = [
                executor.submit(factory, task)
                for executor, task in zip(self._executors, tasks, strict=True)
            ]
            first_error: BaseException | None = None
            for index, creation in enumerate(creations):
                try:
                    self._environments[index] = creation.result()
                except BaseException as exc:
                    first_error = first_error or exc
            if first_error is not None:
                raise first_error
        except BaseException:
            _close_best_effort(self)
            raise
        if any(environment is None for environment in self._environments):
            _close_best_effort(self)
            raise TypeError("environment_factory must return an Environment")
        if len({id(environment) for environment in self._environments}) != len(self._environments):
            _close_best_effort(self)
            raise TypeError("environment_factory must return a distinct Environment for each task")
        if len({type(environment) for environment in self._environments}) > 1:
            _close_best_effort(self)
            raise TypeError("run_batch requires a homogeneous Environment batch")

    def init(self, tasks: Sequence[AgentTask]) -> list[Any]:
        if tuple(tasks) != self._tasks:
            raise RuntimeError("Environment batch initialized with different tasks")
        futures = [
            executor.submit(
                invoke_environment_init,
                environment,
                task,
                seed=self._seed,
                execution_control=self._execution_control,
            )
            for executor, task, environment in zip(
                self._executors, tasks, self._environments, strict=True
            )
        ]
        results: list[Any | None] = [None] * len(futures)
        first_error: BaseException | None = None
        for index, future in enumerate(futures):
            try:
                raw_result = future.result()
                self._initialized[index] = True
                results[index] = normalize_environment_init(raw_result)
            except BaseException as exc:
                first_error = first_error or exc
        if first_error is not None:
            raise first_error
        if any(result is None for result in results):
            raise RuntimeError("Environment init completed without a result")
        return [result for result in results if result is not None]

    def step(
        self,
        actions: Sequence[Any | None],
        active_mask: Sequence[bool],
    ) -> list[Any | None]:
        if len(actions) != len(self._environments) or len(active_mask) != len(self._environments):
            raise RuntimeError("Environment batch step cardinality mismatch")
        transitions: list[Any | None] = [None] * len(self._environments)
        futures: dict[int, concurrent.futures.Future[Any]] = {}
        for index, (environment, action, active) in enumerate(
            zip(self._environments, actions, active_mask, strict=True)
        ):
            if not active:
                continue
            if action is None:
                raise RuntimeError("active Environment slot received no action")
            futures[index] = self._executors[index].submit(environment.step, action)
        for index, future in futures.items():
            transitions[index] = future.result()
        return transitions

    def projector(self, slot_index: int) -> EnvironmentProjector:
        try:
            projector = self._environments[slot_index]
        except IndexError as exc:
            raise RuntimeError(f"invalid Environment slot index {slot_index}") from exc
        return _require_projector(projector)

    def terminate(self, active_mask: Sequence[bool], reason: str) -> None:
        if len(active_mask) != len(self._environments):
            raise RuntimeError("Environment batch terminate cardinality mismatch")
        # Teardown runs one slot at a time, in slot order. Each slot has its own
        # worker now, so submitting them all at once would let two Environments
        # tear down concurrently and in an arbitrary order -- an observable
        # change for anything that records teardown, and no faster in any way
        # that matters. One slot's failure must still not skip the next, so
        # errors are collected and the first is raised once every slot is done.
        first_error: BaseException | None = None
        for index, (initialized, environment, active) in enumerate(
            zip(self._initialized, self._environments, active_mask, strict=True)
        ):
            if not initialized or not active:
                continue
            terminate = getattr(environment, "terminate", None)
            if callable(terminate):
                try:
                    self._executors[index].submit(terminate, reason).result()
                except BaseException as exc:
                    first_error = first_error or exc
        if first_error is not None:
            raise first_error

    def close(self) -> None:
        closed: set[int] = set()
        draining = set()
        first_error: BaseException | None = None
        # Failed factories retain empty slots so later Environments still close
        # on their original workers while construction unwinds.
        # One slot at a time and in slot order, for the reason terminate is.
        for index, environment in enumerate(self._environments):
            if environment is None:
                continue
            identity = id(environment)
            if identity in closed:
                continue
            closed.add(identity)
            close = getattr(environment, "close", None)
            if not callable(close):
                continue
            try:
                # Released on the thread that created it, for the same reason it
                # is stepped there.
                self._executors[index].submit(close).result()
            except EnvironmentCleanupPending as pending:
                # Finish on the slot thread when proof arrives, even if the batch exits.
                worker = self._executors[index]
                pending.cleanup_future = worker.submit(pending.finish, close)
                draining.add(worker)
                first_error = first_error or pending
            except BaseException as exc:
                first_error = first_error or exc
        for executor in self._executors:
            executor.shutdown(wait=executor not in draining)
        if first_error is not None:
            raise first_error


def make_environment_batch(
    tasks: Sequence[AgentTask],
    *,
    environment_batch_factory: Callable[[Sequence[AgentTask]], Any] | None,
    environment_factory: Callable[[AgentTask], Any] | None,
    seed: int | None,
    execution_control: Any,
) -> _EnvironmentBatch:
    if environment_batch_factory is not None:
        batch = environment_batch_factory(tasks)
        if not isinstance(batch, _EnvironmentBatch):
            _close_best_effort(batch)
            raise TypeError("environment_batch_factory must return init/step/terminate/close batch")
        return batch
    assert environment_factory is not None
    return _PerSlotEnvironmentBatch(
        tasks,
        environment_factory,
        seed=seed,
        execution_control=execution_control,
    )


def projector_for(
    environment_batch: _EnvironmentBatch,
    slot_index: int,
    *,
    environment_projector: EnvironmentProjector | None,
) -> EnvironmentProjector:
    if environment_projector is not None:
        return environment_projector
    if not isinstance(environment_batch, _EnvironmentProjectionSource):
        raise TypeError(
            "Environment batch must expose projector(slot_index), or "
            "environment_projector must be provided"
        )
    return _require_projector(environment_batch.projector(slot_index))
