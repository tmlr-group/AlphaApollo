"""Owned single-slot Environment operations with stable worker affinity.

Core tracks operation admission/physical settlement. Apollo owns the Environment
and queues terminate/close behind its last operation, never alongside a step.
"""

from __future__ import annotations

import concurrent.futures
import threading
import uuid
from contextvars import copy_context
from dataclasses import dataclass

from alphacore.execution.cancellation import OperationControl
from alphacore.execution.concurrency import (
    CleanupFailure,
    ResourceLimits,
    ResourceOwner,
    Settlement,
)
from alphacore.execution.thread_work import ThreadWork

from alphaapollo.reasoning.agents.environment_lifecycle import (
    invoke_environment_init,
    normalize_environment_init,
)
from alphaapollo.tool_execution.environments.base import EnvironmentCleanupPending


class _EnvironmentWork(ThreadWork):
    def __init__(self, *args, state, closing):
        super().__init__(*args)
        self._state, self._closing = state, closing

    async def settlement(self):
        proof = await super().settlement()
        if self._closing and self._state.cleanup_failed:
            # A completed close function is not proof that its Environment's
            # resources were released. Keep Core's ownership until reconciliation.
            raise RuntimeError("Environment cleanup has no resource-release acknowledgement")
        return proof


@dataclass
class _EnvironmentSlot:
    executor: concurrent.futures.ThreadPoolExecutor
    environment: object = None
    initialized: bool = False
    close_handle: object = None
    pool_closed: bool = False
    cleanup_failed: bool = False


class SlotEnvironmentDriver:
    def __init__(self, runtime, capacity):
        self.runtime = runtime
        # This private owner bounds local stage operations, not shared model or
        # tool services. The explicit trajectory window supplies its capacity.
        self.owner = ResourceOwner({"environment": ResourceLimits(capacity, capacity)})
        self.namespace = "native-environment-" + uuid.uuid4().hex
        self.cleanup_control = OperationControl(self.namespace + ":cleanup")
        self.slots = {}
        self.handles = []
        self._sequence = 0
        self._lock = threading.Lock()
        self._environment_ids = {}
        self._errors = []

    @property
    def cleanup_errors(self):
        with self._lock:
            return tuple(self._errors)

    def _submit(self, position, function, control, *, closing=False):
        self._sequence += 1
        operation_id = f"{self.namespace}:{position}:{self._sequence}"
        state = self.slots[position]
        # Carry the invoking role's resource ownership onto this slot worker.
        context = copy_context()
        handle = self.owner.submit(
            operation_id=operation_id,
            resource="environment",
            control=control,
            factory=lambda child: _EnvironmentWork(
                operation_id,
                state.executor,
                lambda control: context.run(function, control),
                child,
                state=state,
                closing=closing,
            ),
        )
        self.handles.append(handle)
        return handle

    def submit_init(self, slot, control):
        position = slot.position
        state = _EnvironmentSlot(
            concurrent.futures.ThreadPoolExecutor(
                max_workers=1, thread_name_prefix=f"apollo-native-slot-{position}"
            )
        )
        self.slots[position] = state

        def initialize(child):
            child.check()
            environment = self.runtime._environment_factory(slot.task)
            with self._lock:
                identity = id(environment)
                if identity in self._environment_ids:
                    raise ValueError(
                        "independent trajectories cannot share an Environment instance"
                    )
                self._environment_ids[identity] = position
                state.environment = environment
            child.check()
            value = invoke_environment_init(
                environment, slot.task, seed=self.runtime._seed, execution_control=control
            )
            state.initialized = True
            return normalize_environment_init(value)

        return self._submit(position, initialize, control)

    def submit_episode_schemas(self, position, control):
        from alphaapollo.reasoning.agents.alphaapollo_agent_runtime import _episode_schemas

        def describe(child):
            child.check()
            return _episode_schemas(self.slots[position].environment)

        return self._submit(position, describe, control)

    def submit_step(self, slot, response, control):
        from alphaapollo.reasoning.agents.alphaapollo_agent_runtime import (
            _normalize_messages,
            _normalize_transition,
            _require_projector,
        )

        def step(child):
            child.check()
            environment = self.slots[slot.position].environment
            projector = _require_projector(environment)
            action = projector.project_response(response)
            if self.runtime._execution_control is not None:
                self.runtime._execution_control.validate_action(action)
            if action is None:
                raise RuntimeError("Environment projector returned no action for active slot")
            child.check()
            transition = _normalize_transition(environment.step(action))
            child.check()
            continuation = ()
            if not transition.done and slot.next_turn_index + 1 < self.runtime._max_turns:
                continuation = _normalize_messages(
                    projector.continuation_messages(response, transition)
                )
            return transition, continuation

        return self._submit(slot.position, step, control)

    def submit_close(self, position, reason=None):
        state = self.slots[position]
        if state.close_handle is not None:
            return state.close_handle

        def close(child):
            environment = state.environment
            if environment is None:
                return
            errors = []
            if reason is not None and state.initialized:
                try:
                    terminate = getattr(environment, "terminate", None)
                    if callable(terminate):
                        terminate(reason)
                except BaseException as error:
                    errors.append(error)
            try:
                method = getattr(environment, "close", None)
                if callable(method):
                    try:
                        method()
                    except EnvironmentCleanupPending as pending:
                        pending.finish(method)
            except BaseException as error:
                errors.append(error)
            if errors:
                state.cleanup_failed = True
                with self._lock:
                    self._errors.extend(
                        CleanupFailure(f"{self.namespace}:{position}:cleanup", error)
                        for error in errors
                    )
                raise errors[0]
            # Retain failed cleanup objects; successful closure can release them.
            with self._lock:
                self._environment_ids.pop(id(environment), None)
                state.environment = None

        state.close_handle = self._submit(position, close, self.cleanup_control, closing=True)
        return state.close_handle

    def reconcile_cleanup(self, proof):
        if not isinstance(proof, Settlement):
            raise TypeError("Environment reconciliation requires explicit Settlement proof")
        if not any(
            state.cleanup_failed
            and state.close_handle is not None
            and state.close_handle.operation_id == proof.operation_id
            for state in self.slots.values()
        ):
            raise ValueError("Only an unacknowledged Environment cleanup can be reconciled here")
        self.owner.reconcile(proof)

    def release_worker(self, position):
        state = self.slots[position]
        if not state.pool_closed:
            # Called only after close's physical-settlement acknowledgement.
            state.executor.shutdown(wait=True)
            state.pool_closed = True
