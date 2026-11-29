"""Bounded, opt-in Workflow DAG interpretation over Core-owned Native roles.

The caller loop owns DAG state and journal publication. Worker threads own only
one Native run_batch call. Local return and Native cleanup must both settle
before a role permit is released. A stopped caller never closes borrowed owners.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import threading
import uuid
import weakref

from alphacore.execution.cancellation import OperationControl
from alphacore.execution.concurrency import (
    AdmissionQueueFull,
    CleanupFailure,
    CloseReport,
    ConflictClaim,
)
from alphacore.execution.thread_work import ThreadWork

from alphaapollo.reasoning.agents.alphaapollo_agent_runtime import AlphaApolloAgentRuntime
from alphaapollo.records.workflow.models import StepResult, WorkflowResult
from alphaapollo.tool_execution.control import RunControl, held_role_resource
from alphaapollo.workflows.generation_binding import WorkflowGenerationBinding


def isolated_environment_factory(factory):
    """Reject duplicate live Environment instances across composed Native roles."""
    from alphaapollo.workflows.setup.environment import _OwnedEnvironment

    seen = weakref.WeakValueDictionary()
    retained = {}
    lock = threading.Lock()

    def create(task):
        environment = factory(task)
        raw = (
            environment._environment if isinstance(environment, _OwnedEnvironment) else environment
        )
        key = id(raw)
        with lock:
            if seen.get(key) is raw or retained.get(key) is raw:
                # Closing the rejected wrapper would destroy the first role's resource.
                raise ValueError("parallel roles cannot share an Environment instance")
            try:
                seen[key] = raw
            except TypeError:
                retained[key] = raw
        if isinstance(environment, _OwnedEnvironment):
            environment._strict_cleanup = True
        return environment

    return create


def validate_role_binding(binding, runtimes, control):
    if not isinstance(binding, WorkflowGenerationBinding) or binding.role_resource is None:
        raise ValueError("parallel Workflow requires a role_resource generation binding")
    binding.owner.resource_limits(binding.role_resource)
    if binding.role_resource in binding.runtimes.values():
        raise ValueError("role admission and generation must use distinct resource IDs")
    if not isinstance(control, RunControl):
        raise ValueError("parallel Workflow requires a shared RunControl")
    for name, runtime in runtimes.items():
        if (
            not isinstance(runtime, AlphaApolloAgentRuntime)
            or runtime._scheduling.mode != "independent"
            or runtime._execution_control is not control
        ):
            raise ValueError(
                "parallel roles require independent Native runtimes bound to this RunControl"
            )
        resource = binding.runtimes.get(name)
        if resource is None or not runtime._generation_dispatcher.is_bound_to(
            binding.owner, resource
        ):
            raise ValueError(f"runtime {name!r} uses a different generation owner or resource")


class _RoleWork:
    def __init__(self, session, slot, runtime, operation_id, child):
        self.runtime = runtime

        def run(control):
            control.check()
            target = session.plan.get_role(session.plan.get_step(slot.current_step).role).target
            token = held_role_resource.set((session.binding.owner, session.binding.role_resource))
            try:
                output = session.executor._run_agent_group(target, [slot])[0]
            finally:
                held_role_resource.reset(token)
            record = StepResult(
                slot.workflow_input.input_id,
                slot.current_step,
                session.plan.get_step(slot.current_step).role,
                1,
                0,
                output,
            )
            with session.lock:
                session.observed[(slot.input_index, slot.current_step)] = record
            return record

        self.work = ThreadWork(operation_id, session.pool, run, child)

    async def result(self):
        return await self.work.result()

    def request_cancel(self, reason):
        self.work.request_cancel(reason)
        self.runtime.terminate(reason)

    async def settlement(self):
        proof = await self.work.settlement()
        while True:
            report = self.runtime.cleanup_report
            if report is None or report.closed:
                return proof
            if report.cleanup_errors and not report.unresolved_operation_ids:
                raise RuntimeError("Native role cleanup failed")
            await asyncio.sleep(0.01)


def _role_reached_completion(output):
    """Accept a terminal role result the Environment itself marked successful.

    Native roles end with ``final``/``completed``/``model_output`` reasons, while
    domain Environments (Circle Packing) terminate with their own reason strings
    and carry the verdict on the last transition: ``done`` with ``success``. A
    truncated reply or an empty final answer still fails the join in both cases.
    """
    if output.output_truncated or not output.final_text.strip():
        return False
    transition = output.turns[-1].environment_transition if output.turns else None
    verdict = getattr(transition, "success", None)
    if verdict is False:
        return False
    if output.termination_reason in {"final", "completed", "model_output"}:
        return True
    return getattr(transition, "done", False) is True and verdict is True


class _ParallelSession:
    def __init__(self, executor, inputs):
        self.executor, self.plan, self.inputs = executor, executor.workflow, inputs
        self.options = self.plan.config.parallel
        from alphaapollo.workflows.graph import validate_parallel_graph

        self.steps = tuple(
            self.plan.get_step(name)
            for name in validate_parallel_graph(
                {s.id: s for s in self.plan.config.steps},
                {r.id: r for r in self.plan.config.roles},
                self.options.inputs,
                self.plan.output_step_id,
                ValueError,
            )
        )
        self.binding = executor._role_binding
        self.parent = executor._execution_control
        self.scope = OperationControl(
            "workflow-dag-" + uuid.uuid4().hex, deadline=self.parent.deadline
        )
        self.unsubscribe = self.parent.add_callback(lambda: self.scope.cancel("workflow stopped"))
        limits = self.binding.owner.resource_limits(self.binding.role_resource)
        try:
            self.pool = concurrent.futures.ThreadPoolExecutor(
                max_workers=min(limits.max_running, self.options.max_parallel_roles),
                thread_name_prefix="apollo-workflow-role",
            )
        except BaseException:
            self.unsubscribe()
            self.scope.close()
            raise
        self.handles = []
        self.observed, self.published = {}, set()
        self.lock = threading.Lock()
        self.finished = threading.Event()
        self.cleanup_errors = []

    def publish(self):
        # Called on the coordinator, then on its drain thread after it has exited.
        with self.lock:
            pending = [
                (key, record) for key, record in self.observed.items() if key not in self.published
            ]
        for key, record in pending:
            self.published.add(key)
            if self.executor._step_observer is not None:
                self.executor._step_observer(record)

    def report(self):
        pending = tuple(h.operation_id for h in self.handles if not h.settlement_done)
        return CloseReport(
            self.finished.is_set() and not self.cleanup_errors, pending, tuple(self.cleanup_errors)
        )

    def drain(self):
        try:
            for handle in self.handles:
                proof = handle.settlement_blocking()
                self.cleanup_errors.extend(
                    CleanupFailure(handle.operation_id, error) for error in proof.cleanup_errors
                )
            self.pool.shutdown(wait=True)
            self.publish()
        except BaseException as error:
            self.cleanup_errors.append(CleanupFailure(self.scope.scope_id, error))
        finally:
            self.unsubscribe()
            self.scope.close()
            self.finished.set()

    async def execute(self):
        from alphaapollo.workflows.executor import WorkflowExecutionError, _ExecutionSlot

        steps = self.steps
        remaining = [(i, step.id) for i in range(len(self.inputs)) for step in steps]
        committed, active = {}, {}
        completed = asyncio.Queue()

        async def observe(key, handle):
            try:
                record = await handle.result()
                proof = await handle.settlement()
                if proof.cleanup_errors:
                    raise WorkflowExecutionError("role settlement contains cleanup errors")
                await completed.put((key, record, None))
            except BaseException as error:
                await completed.put((key, None, error))

        try:
            while remaining or active:
                self.parent.check()
                self.scope.check()
                admission_blocked = False
                for key in tuple(remaining):
                    if len(active) >= self.options.max_parallel_roles:
                        break
                    index, step_id = key
                    sources = self.options.inputs[step_id]
                    if any((index, source) not in committed for source in sources.values()):
                        continue
                    named = {
                        name: committed[index, source].output for name, source in sources.items()
                    }
                    history = [
                        committed[index, step.id]
                        for step in self.steps
                        if step.id in sources.values()
                    ]
                    slot = _ExecutionSlot(
                        index, self.inputs[index], 0, step_id, history=history, named_inputs=named
                    )
                    target = self.plan.get_role(self.plan.get_step(step_id).role).target
                    runtime = self.executor._runtimes[target]
                    operation_id = f"{self.scope.scope_id}:{index}:{step_id}"

                    def start(child, slot=slot, runtime=runtime, operation_id=operation_id):
                        return _RoleWork(self, slot, runtime, operation_id, child)

                    try:
                        handle = self.binding.owner.submit(
                            operation_id=operation_id,
                            resource=self.binding.role_resource,
                            control=self.scope,
                            conflicts=(ConflictClaim(f"apollo-runtime:{id(runtime)}"),),
                            factory=start,
                        )
                    except AdmissionQueueFull:
                        # The shared role queue is temporarily saturated. Leave
                        # the node ready and retry as settlements release
                        # capacity; loop-top checks still enforce stop and
                        # deadline instead of aborting healthy work.
                        admission_blocked = True
                        break
                    self.handles.append(handle)
                    active[key] = asyncio.create_task(observe(key, handle))
                    remaining.remove(key)
                if not active and not admission_blocked:
                    raise WorkflowExecutionError("parallel DAG has no runnable node")
                try:
                    key, record, error = await asyncio.wait_for(completed.get(), 0.05)
                except asyncio.TimeoutError:
                    continue
                await active.pop(key)
                self.publish()
                if error is not None:
                    raise error
                self.parent.check()
                self.scope.check()
                if not _role_reached_completion(record.output):
                    raise WorkflowExecutionError(f"required role {key[1]!r} did not complete")
                committed[key] = record
            self.parent.check()
            self.scope.check()
            results = []
            for index, item in enumerate(self.inputs):
                records = [committed[index, step.id] for step in steps]
                selected = committed[index, self.plan.output_step_id]
                results.append(
                    WorkflowResult(
                        item.input_id,
                        self.plan.name,
                        tuple(records),
                        selected.output,
                        selected.step_id,
                        0,
                        "completed",
                    )
                )
            return results
        except BaseException as error:
            self.parent.cancel()
            self.scope.cancel("parallel workflow failed")
            try:
                error.workflow_parallel_session = self
            except (AttributeError, TypeError):
                pass
            raise
        finally:
            for task in active.values():
                task.cancel()
            await asyncio.gather(*active.values(), return_exceptions=True)
            try:
                threading.Thread(
                    target=self.drain, name="apollo-workflow-drain", daemon=True
                ).start()
            except BaseException as error:
                self.cleanup_errors.append(CleanupFailure(self.scope.scope_id, error))
                self.finished.set()


def run_parallel(executor, inputs):
    from alphaapollo.workflows.executor import _coerce_inputs, _validate_unique_input_ids

    materialized = _coerce_inputs(inputs)
    _validate_unique_input_ids(materialized)
    if any(item.task_payload for item in materialized):
        raise ValueError("parallel Workflow currently accepts public inputs without task_payload")
    if not materialized:
        return []
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        pass
    else:
        raise RuntimeError("invoke synchronous Workflow execution outside a running event loop")
    if not executor._parallel_lock.acquire(blocking=False):
        raise RuntimeError("parallel Workflow is already running")
    try:
        if (
            executor._parallel_session is not None
            and not executor._parallel_session.report().closed
        ):
            raise RuntimeError("previous parallel Workflow has unresolved work")
        session = _ParallelSession(executor, materialized)
        executor._parallel_session = session
        result = asyncio.run(session.execute())
        if not session.finished.wait(1):
            raise RuntimeError("parallel Workflow cleanup remains unresolved")
        if not session.report().closed:
            raise RuntimeError("parallel Workflow cleanup failed")
        return result
    finally:
        executor._parallel_lock.release()
