"""Bounded trajectory progression; Core remains the only generation dispatcher.

Only admitted trajectories have coroutines/workers. A coroutine advances one
slot in order; completion of another slot is never a per-turn barrier. Cleanup
outlives a cancelled caller when physical work has not acknowledged completion.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import math
import os
import threading
import time
import uuid
from dataclasses import replace

from alphacore.execution.cancellation import OperationCancelled, OperationControl
from alphacore.execution.concurrency import AdmissionQueueFull, CleanupFailure, CloseReport

from alphaapollo.reasoning.agents.agent_runtime import AgentTurn
from alphaapollo.reasoning.agents.alphaapollo_agent_runtime import (
    _content_of,
    _is_cancellation,
    _termination_reason,
    _uses_episode_schemas,
    _validate_generation_requests,
    _validate_generation_responses,
    _validate_tasks,
)
from alphaapollo.reasoning.agents.events import RuntimeStage
from alphaapollo.reasoning.agents.native_scheduling import NativeCleanupError
from alphaapollo.reasoning.agents.slot_environment import SlotEnvironmentDriver
from alphaapollo.reasoning.agents.trajectory_slot import _TrajectorySlot


async def _outcome(awaitable):
    # BaseException must be data inside a Task, including KeyboardInterrupt.
    try:
        return True, await awaitable
    except BaseException as error:
        return False, error


class _RolloutSession:
    def __init__(self, runtime, tasks):
        self.runtime = runtime
        self.slots = [_TrajectorySlot(task, index) for index, task in enumerate(tasks)]
        self.scope_id = "native-rollout-" + uuid.uuid4().hex
        parent = runtime._execution_control
        self.control = OperationControl(self.scope_id, deadline=getattr(parent, "deadline", None))
        self.driver = SlotEnvironmentDriver(runtime, runtime._scheduling.max_active_trajectories)
        self.unsubscribe = (
            None
            if parent is None
            else parent.add_callback(lambda: self.request_stop("run stopped"))
        )
        self.generation_handles = []
        self.slot_controls = []
        self.primary_error = None
        self.secondary_errors = []
        self._request_ids = set()
        self._sample_keys = set()
        self._versions = {}
        self._expected_version = self._current_version()
        self._lock = threading.Lock()
        self._cleanup_started = False
        self._cleanup_errors = []
        self.finished = concurrent.futures.Future()

    def _current_version(self):
        try:
            return self.runtime._generation_dispatcher.backend.current_provenance.weights_version
        except AttributeError:
            return None

    def check(self):
        if self.runtime._execution_control is not None:
            self.runtime._execution_control.check()
        self.control.check()

    def check_weights(self):
        self.check()
        if self._expected_version is not None and self._current_version() != self._expected_version:
            raise RuntimeError("Native rollout weights_version changed before batch settlement")

    def request_stop(self, reason="native rollout stopped"):
        self.control.cancel(reason)

    def fail(self, error):
        if self.primary_error is None:
            self.primary_error = error
        elif error is not self.primary_error and not isinstance(
            error, (asyncio.CancelledError, OperationCancelled)
        ):
            self.secondary_errors.append(error)
        self.request_stop("native batch failed")

    def _register_request(self, request):
        _validate_generation_requests([request])
        if request.request_id in self._request_ids:
            raise RuntimeError("duplicate Native generation request_id")
        key = (request.group_id, request.sample_id)
        if key in self._sample_keys:
            raise RuntimeError("duplicate Native generation group/sample identity")
        self._request_ids.add(request.request_id)
        self._sample_keys.add(key)

    def _validate_version(self, response):
        provenance = getattr(response, "provenance", None)
        if provenance is None:
            return
        version = provenance.weights_version
        if self._expected_version is not None and version != self._expected_version:
            raise RuntimeError("Native response weights_version differs from admitted rollout")
        expected = self._versions.setdefault(provenance.policy_model, version)
        if version != expected:
            raise RuntimeError("Native rollout mixed weights_version values")

    def emit(self, slot, kind, **fields):
        if self.runtime._event_observer is not None:
            self.runtime._emit_event(
                {
                    "kind": kind,
                    "rollout_id": self.scope_id,
                    "task_id": slot.task.task_id,
                    "slot_index": slot.position,
                    "turn_index": slot.next_turn_index,
                    "scheduling_mode": "independent",
                    **fields,
                }
            )

    async def _value(self, handle):
        value = await handle.result()
        await handle.settlement()
        return value

    async def submit_generation(self, request, scope):
        # Only the bounded set of active slots waits here. A rejected submission
        # has not started, so the same prepared request can safely be admitted later.
        while True:
            self.check_weights()
            try:
                return self.runtime._generation_dispatcher.submit(request, control=scope)
            except AdmissionQueueFull:
                await asyncio.sleep(0.05)

    async def run_slot(self, slot):
        stage = RuntimeStage.INIT
        scope = self.control.child(f"{self.scope_id}:{slot.position}")
        self.slot_controls.append(scope)
        runtime = self.runtime
        try:
            self.check()
            started = time.perf_counter()
            initial = await self._value(self.driver.submit_init(slot, scope))
            self.check()
            slot.initialize(initial)
            runtime._observe(stage, (slot.task,), time.perf_counter() - started)
            while slot.active:
                self.check()
                stage = RuntimeStage.GENERATE
                episode_schemas = None
                if _uses_episode_schemas(slot.task):
                    episode_schemas = await self._value(
                        self.driver.submit_episode_schemas(slot.position, scope)
                    )
                request = runtime._request_for(slot, episode_schemas=episode_schemas)
                self._register_request(request)
                started = time.perf_counter()
                handle = await self.submit_generation(request, scope)
                self.generation_handles.append(handle)
                response = await self._value(handle)
                self.check()
                _validate_generation_responses([request], [response])
                self._validate_version(response)
                runtime._observe(stage, (slot.task,), time.perf_counter() - started)
                if runtime._event_observer is not None:
                    from alphaapollo.reasoning.agents.evidence import generation_response_record

                    self.emit(
                        slot,
                        "generation_completed",
                        request_id=request.request_id,
                        response=generation_response_record(response),
                    )
                self.check()
                stage = RuntimeStage.ENVIRONMENT_STEP
                started = time.perf_counter()
                transition, continuation = await self._value(
                    self.driver.submit_step(slot, response, scope)
                )
                self.check()
                runtime._observe(stage, (slot.task,), time.perf_counter() - started)
                turn_index = slot.next_turn_index
                slot.record(
                    AgentTurn(turn_index, request, response, transition),
                    final_text=_content_of(response),
                    continuation_messages=continuation,
                )
                if continuation and runtime._execution_control is not None:
                    runtime._execution_control.commit_turn(slot.turns[-1], slot.message_snapshot())
                if runtime._event_observer is not None:
                    from alphaapollo.reasoning.agents.evidence import environment_transition_record

                    self.emit(
                        slot,
                        "turn_completed",
                        turn_index=turn_index,
                        request_id=request.request_id,
                        transition=environment_transition_record(transition),
                    )
                if transition.done:
                    slot.finish(_termination_reason(transition))
                elif slot.next_turn_index >= runtime._max_turns:
                    slot.finish("max_turns")
            reason = "max_turns" if slot.termination_reason == "max_turns" else None
            await self._value(self.driver.submit_close(slot.position, reason))
            self.driver.release_worker(slot.position)
            result = slot.result()
            return slot.position, replace(
                result,
                metadata={
                    **result.metadata,
                    "native_scheduling": {
                        "mode": "independent",
                        "max_active_trajectories": runtime._scheduling.max_active_trajectories,
                        "cleanup_timeout_s": runtime._scheduling.cleanup_timeout_s,
                    },
                },
            )
        except BaseException as error:
            if isinstance(error, OperationCancelled) and runtime._execution_control is not None:
                try:
                    runtime._execution_control.check()
                except BaseException as stopped:
                    error = stopped
            try:
                error.runtime_stage = stage
            except Exception:
                pass
            self.fail(error)
            raise error

    def begin_cleanup(self):
        with self._lock:
            if self._cleanup_started:
                return
            self._cleanup_started = True
        reason = None
        if self.primary_error is not None or self.control.cancelled:
            reason = (
                "cancelled"
                if _is_cancellation(self.primary_error)
                or isinstance(self.primary_error, OperationCancelled)
                or self.primary_error is None
                else "runtime_error"
            )
        for position in self.driver.slots:
            try:
                self.driver.submit_close(position, reason)
            except BaseException as error:
                self._cleanup_errors.append(CleanupFailure(self.scope_id, error))
        try:
            threading.Thread(target=self._drain, name="apollo-native-cleanup", daemon=True).start()
        except BaseException as error:
            self._cleanup_errors.append(CleanupFailure(self.scope_id, error))
            self.finished.set_result(self.report())

    def _drain(self):
        try:
            for handle in (*self.generation_handles, *self.driver.handles):
                handle.settlement_blocking()
            for position, state in self.driver.slots.items():
                if state.close_handle is not None:
                    try:
                        state.close_handle.result_blocking()
                    except BaseException as error:
                        if not any(e.error is error for e in self.driver.cleanup_errors):
                            self._cleanup_errors.append(CleanupFailure(self.scope_id, error))
                self.driver.release_worker(position)
            report = self.driver.owner.close()
            self._cleanup_errors.extend(report.cleanup_errors)
            self.driver.cleanup_control.close()
            self.control.close()
            for scope in self.slot_controls:
                scope.close()
            if self.unsubscribe is not None:
                self.unsubscribe()
            errors = (*self.driver.cleanup_errors, *self._cleanup_errors)
            self.finished.set_result(CloseReport(report.closed and not errors, (), errors))
        except BaseException as error:
            self._cleanup_errors.append(CleanupFailure(self.scope_id, error))
            self.finished.set_result(self.report())

    def report(self):
        if self.finished.done():
            return self.finished.result()
        pending = tuple(
            h.operation_id
            for h in (*self.generation_handles, *self.driver.handles)
            if not h.settlement_done
        )
        return CloseReport(
            False,
            pending or (self.scope_id + ":cleanup",),
            (*self.driver.cleanup_errors, *self._cleanup_errors),
        )

    async def wait_cleanup(self, timeout):
        if type(timeout) not in {float, int} or not math.isfinite(timeout) or timeout < 0:
            raise ValueError("timeout must be finite and nonnegative")
        try:
            return await asyncio.wait_for(
                asyncio.shield(asyncio.wrap_future(self.finished)), timeout
            )
        except asyncio.TimeoutError:
            return self.report()

    def close(self, timeout):
        if type(timeout) not in {float, int} or not math.isfinite(timeout) or timeout < 0:
            raise ValueError("timeout must be finite and nonnegative")
        if not self.finished.done():
            self.request_stop()
        try:
            return self.finished.result(timeout=timeout)
        except concurrent.futures.TimeoutError:
            return self.report()


async def run_independent(runtime, tasks):
    tasks = _validate_tasks(tasks)
    if not tasks:
        return []
    runtime._validate_task_tool_grants(tasks)
    if os.getpid() != runtime._independent_pid:
        raise RuntimeError("Create an independent Native runtime in each process")
    control = runtime._execution_control
    if control is not None:
        control.check()
        if (
            control.continuation_messages() is not None
            or control.history_messages() is not None
            or control.history_answer_only()
        ):
            raise ValueError("independent scheduling requires fresh trajectories without history")
    if not runtime._rollout_lock.acquire(blocking=False):
        raise RuntimeError("This Native runtime already has an active rollout batch")
    session = None
    active = set()
    try:
        if runtime._rollout_session is not None:
            previous = runtime._rollout_session.report()
            if not previous.closed:
                raise NativeCleanupError(previous)
        session = _RolloutSession(runtime, tasks)
        runtime._rollout_session = session
        completed = asyncio.Queue()
        results = [None] * len(tasks)
        remaining = iter(session.slots)

        def admit():
            session.check()
            slot = next(remaining, None)
            if slot is None:
                return False
            task = asyncio.create_task(_outcome(session.run_slot(slot)))
            active.add(task)
            task.add_done_callback(completed.put_nowait)
            return True

        for _ in range(min(len(tasks), runtime._scheduling.max_active_trajectories)):
            admit()
        while active:
            # Slot teardown has independent ownership and may outlive a caller
            # stop. Observe the stop even when no slot can post a completion.
            try:
                task = await asyncio.wait_for(completed.get(), 0.05)
            except asyncio.TimeoutError:
                task = None
            if task is None:
                if session.primary_error is not None:
                    raise session.primary_error
                session.check()
                continue
            active.remove(task)
            succeeded, value = task.result()
            if not succeeded:
                raise session.primary_error or value
            position, result = value
            results[position] = result
            if session.primary_error is not None:
                raise session.primary_error
            admit()
        return results
    except BaseException as error:
        if session is not None:
            session.fail(error)
            if session.primary_error is not error:
                raise session.primary_error from session.primary_error.__cause__
        raise
    finally:
        try:
            if session is not None:
                for task in active:
                    task.cancel()
                runtime._last_rollout_turns = tuple(
                    (slot.task.task_id, tuple(slot.turns)) for slot in session.slots
                )
                session.begin_cleanup()
                try:
                    if active:
                        await asyncio.gather(*active, return_exceptions=True)
                    report = await session.wait_cleanup(runtime._scheduling.cleanup_timeout_s)
                except BaseException as interrupted:
                    session.fail(interrupted)
                    report = session.report()
                    if session.primary_error is interrupted:
                        raise
                if not report.closed:
                    if control is not None:
                        if hasattr(control, "cleanup_unknown"):
                            control.cleanup_unknown.extend(
                                operation_id
                                for operation_id in report.unresolved_operation_ids
                                if operation_id not in control.cleanup_unknown
                            )
                        if hasattr(control, "cleanup_errors"):
                            control.cleanup_errors.extend(
                                str(e.error) for e in report.cleanup_errors
                            )
                    if session.primary_error is None:
                        raise NativeCleanupError(report)
                if session.primary_error is not None:
                    try:
                        session.primary_error.native_cleanup_report = report
                        session.primary_error.native_rollout_turns = runtime._last_rollout_turns
                        session.primary_error.native_secondary_errors = tuple(
                            session.secondary_errors
                        )
                    except Exception:
                        pass
        finally:
            runtime._rollout_lock.release()
