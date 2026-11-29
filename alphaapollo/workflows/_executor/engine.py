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

"""Batched Workflow orchestration engine and runtime/verifier group dispatch."""

from __future__ import annotations

import math
import threading
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING

from alphaapollo.reasoning.agents import AgentResult, AgentRuntime, AgentTask
from alphaapollo.reasoning.verification import (
    VerificationContractError,
    VerificationRequest,
    VerificationResult,
    Verifier,
)
from alphaapollo.reasoning.verification.base import _validate_result_batch
from alphaapollo.records.workflow.models import (
    StepResult,
    WorkflowInput,
    WorkflowResult,
    WorkflowStepOutput,
)
from alphaapollo.tool_execution.control import StopRequested, process_interrupted
from alphaapollo.workflows._executor.prompts import (
    _build_agent_task,
    _build_verification_request,
    _select_verification_candidate,
)
from alphaapollo.workflows._executor.recovery import (
    _assemble_results,
    _memory_complete,
    _record_and_advance,
    _record_memory_provenance,
    _restore_memory_execution,
    _select_transition,
)
from alphaapollo.workflows._executor.state import (
    WorkflowExecutionError,
    _coerce_inputs,
    _ExecutionSlot,
    _validate_registry,
    _validate_unique_input_ids,
)
from alphaapollo.workflows.plans import WorkflowPlan

if TYPE_CHECKING:
    from alphaapollo.workflows.memory import WorkflowMemorySession


class WorkflowExecutor:
    """Interpret one immutable plan over injected Runtime and Verifier registries.

    Every scheduling round groups slots by the exact same step and resource
    target. Each group is sent through exactly one ``run_batch`` or
    ``verify_batch`` call, and the returned positions are matched back without
    sorting. Workflow input order is restored when results are assembled.

    ``stop_condition`` allows an external lifecycle owner to stop a single
    input after a node has been recorded. It requires a single replica, either
    a plan without an ensemble or an explicit ``branch_index``. The result retains
    the last real output and its step id; its status is ``incomplete`` unless the
    configured output node was reached. Callback exceptions propagate.

    ``branch_index`` executes only that replica with its original identity and
    returns its actual output, including abstentions. The caller owns selection
    across independently executed replicas. Omit it for normal batched selection.
    """

    def __init__(
        self,
        workflow: WorkflowPlan,
        runtimes: Mapping[str, AgentRuntime],
        verifiers: Mapping[str, Verifier],
        memory: WorkflowMemorySession | None = None,
        step_observer: Callable[[StepResult], None] | None = None,
        *,
        stop_condition: Callable[[], bool] | None = None,
        branch_index: int | None = None,
        role_binding=None,
        execution_control=None,
    ) -> None:
        if not isinstance(workflow, WorkflowPlan):
            raise TypeError("workflow must be a Workflow")
        if stop_condition is not None:
            if not callable(stop_condition):
                raise TypeError("stop_condition must be callable")
            if workflow.config.ensemble is not None and branch_index is None:
                raise ValueError("stop_condition does not support Workflow ensembles")
        if branch_index is not None and (
            type(branch_index) is not int or not 0 <= branch_index < workflow.ensemble_replicas
        ):
            raise ValueError("branch_index must select an existing Workflow replica")
        self.workflow = workflow
        self._runtimes = _validate_registry(runtimes, "runtimes", "run_batch")
        self._verifiers = _validate_registry(verifiers, "verifiers", "verify_batch")
        self._memory = memory
        self._stop_condition = stop_condition
        self._branch_index = branch_index
        if step_observer is not None and not callable(step_observer):
            raise TypeError("step_observer must be callable when provided")
        self._step_observer = step_observer
        self._role_binding = role_binding
        self._execution_control = execution_control
        self._parallel_session = None
        self._parallel_lock = threading.Lock()
        if workflow.config.parallel is not None:
            if memory is not None or stop_condition is not None or branch_index is not None:
                raise ValueError(
                    "parallel workflow does not support memory, stop_condition or replicas"
                )
            from alphaapollo.workflows.parallel import validate_role_binding

            validate_role_binding(role_binding, self._runtimes, execution_control)
        self._validate_targets()

    def run(self, workflow_input: WorkflowInput) -> WorkflowResult:
        """Execute one input through the same batch-first code path."""

        if not isinstance(workflow_input, WorkflowInput):
            raise TypeError("workflow_input must be a WorkflowInput")
        return self.run_batch((workflow_input,))[0]

    @property
    def parallel_cleanup_report(self):
        return None if self._parallel_session is None else self._parallel_session.report()

    @property
    def parallel_step_results(self):
        session = self._parallel_session
        if session is None:
            return ()
        with session.lock:
            return tuple(value for _, value in sorted(session.observed.items()))

    def close(self, timeout=1.0):
        """Bound waiting for owned DAG work; do not close borrowed runtime/resources."""
        if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout < 0:
            raise ValueError("timeout must be finite and nonnegative")
        session = self._parallel_session
        if session is None:
            return None
        if not session.finished.is_set():
            session.parent.cancel()
            session.scope.cancel("Workflow closed")
        session.finished.wait(timeout)
        return session.report()

    def run_batch(self, inputs: Sequence[WorkflowInput]) -> list[WorkflowResult]:
        """Execute inputs while batching slots at identical Workflow steps."""

        if self.workflow.config.parallel is not None:
            from alphaapollo.workflows.parallel import run_parallel

            return run_parallel(self, inputs)
        materialized = _coerce_inputs(inputs)
        if not materialized:
            return []
        if self._stop_condition is not None and len(materialized) != 1:
            raise ValueError("stop_condition requires a single Workflow input")
        _validate_unique_input_ids(materialized)
        all_slots = tuple(
            _ExecutionSlot(
                input_index=input_index,
                workflow_input=workflow_input,
                branch_index=branch_index,
                current_step=self.workflow.entry_step,
            )
            for input_index, workflow_input in enumerate(materialized)
            for branch_index in (
                range(self.workflow.ensemble_replicas)
                if self._branch_index is None
                else (self._branch_index,)
            )
        )
        if self._memory is not None:
            for slot in all_slots:
                self._restore_memory_execution(slot)
        active = [slot for slot in all_slots if not slot.completed]

        while active:
            grouped: dict[tuple[str, str, str], list[_ExecutionSlot]] = {}
            for slot in active:
                step = self.workflow.get_step(slot.current_step)
                role = self.workflow.get_role(step.role)
                grouped.setdefault((step.kind, step.id, role.target), []).append(slot)

            produced: dict[tuple[int, int], tuple[WorkflowStepOutput, StepResult]] = {}
            for (kind, _step_id, target), slots in grouped.items():
                if process_interrupted():
                    raise StopRequested("process interrupted; no further Workflow dispatch")
                if kind == "agent":
                    outputs = self._run_agent_group(target, slots)
                else:
                    outputs = self._run_verifier_group(target, slots)
                for slot, output in zip(slots, outputs, strict=True):
                    record = self._next_step_result(slot, output)
                    if self._step_observer is not None:
                        self._step_observer(record)
                    produced[slot.key] = (output, record)

            next_active: list[_ExecutionSlot] = []
            for slot in active:
                output, record = produced[slot.key]
                self._record_and_advance(slot, output, record=record)
                if not slot.completed:
                    next_active.append(slot)
            active = next_active

        return self._assemble_results(materialized, all_slots)

    def _validate_targets(self) -> None:
        for step in self.workflow.config.steps:
            role = self.workflow.get_role(step.role)
            registry = self._runtimes if step.kind == "agent" else self._verifiers
            noun = "runtime" if step.kind == "agent" else "verifier"
            if role.target not in registry:
                raise ValueError(f"step {step.id!r} targets missing {noun} {role.target!r}")

    def _run_agent_group(
        self,
        target: str,
        slots: Sequence[_ExecutionSlot],
    ) -> list[AgentResult]:
        runtime = self._runtimes[target]
        tasks = [self._agent_task(slot) for slot in slots]
        outputs = runtime.run_batch(tasks)
        if not isinstance(outputs, list):
            raise WorkflowExecutionError(f"runtime {target!r}.run_batch() must return a list")
        if len(outputs) != len(tasks):
            raise WorkflowExecutionError(
                f"runtime {target!r}.run_batch() returned {len(outputs)} results for "
                f"{len(tasks)} tasks"
            )
        for index, (task, output) in enumerate(zip(tasks, outputs, strict=True)):
            if not isinstance(output, AgentResult):
                raise WorkflowExecutionError(
                    f"runtime {target!r} result {index} is not an AgentResult"
                )
            if output.task_id != task.task_id:
                raise WorkflowExecutionError(
                    f"runtime {target!r} changed task identity at index {index}: "
                    f"expected {task.task_id!r}, got {output.task_id!r}"
                )
        return outputs

    def _run_verifier_group(
        self,
        target: str,
        slots: Sequence[_ExecutionSlot],
    ) -> list[VerificationResult]:
        verifier = self._verifiers[target]
        requests = [
            _select_verification_candidate(
                slot,
                self._verification_request(slot),
                verifier=verifier,
            )
            for slot in slots
        ]
        outputs = verifier.verify_batch(requests)
        try:
            return _validate_result_batch(
                requests,
                outputs,
                verifier=f"verifier {target!r}",
            )
        except VerificationContractError as exc:
            raise WorkflowExecutionError(str(exc)) from exc

    def _agent_task(self, slot: _ExecutionSlot) -> AgentTask:
        return _build_agent_task(
            self.workflow,
            slot,
            memory=self._memory,
            record_provenance=self._record_memory_provenance,
        )

    def _record_memory_provenance(self, slot: _ExecutionSlot) -> None:
        assert self._memory is not None
        _record_memory_provenance(self._memory, self.workflow, slot)

    def _restore_memory_execution(self, slot: _ExecutionSlot) -> None:
        assert self._memory is not None
        _restore_memory_execution(self._memory, self.workflow, slot)

    def _memory_complete(self, slot: _ExecutionSlot) -> bool:
        assert self._memory is not None
        return _memory_complete(self._memory, slot)

    def _verification_request(self, slot: _ExecutionSlot) -> VerificationRequest:
        return _build_verification_request(self.workflow, slot)

    def _next_step_result(
        self,
        slot: _ExecutionSlot,
        output: WorkflowStepOutput,
    ) -> StepResult:
        step = self.workflow.get_step(slot.current_step)
        iteration = slot.step_counts.get(step.id, 0) + 1
        return StepResult(
            input_id=slot.workflow_input.input_id,
            step_id=step.id,
            role=step.role,
            iteration=iteration,
            branch_index=slot.branch_index,
            output=output,
        )

    def _record_and_advance(
        self,
        slot: _ExecutionSlot,
        output: WorkflowStepOutput,
        *,
        record: StepResult,
    ) -> None:
        _record_and_advance(
            self.workflow,
            slot,
            output,
            record=record,
            memory=self._memory,
            stop_condition=self._stop_condition,
        )

    def _select_transition(
        self,
        slot: _ExecutionSlot,
        output: WorkflowStepOutput,
    ) -> tuple[int, str | None] | None:
        return _select_transition(self.workflow, slot, output)

    def _assemble_results(
        self,
        inputs: Sequence[WorkflowInput],
        all_slots: Sequence[_ExecutionSlot],
    ) -> list[WorkflowResult]:
        return _assemble_results(
            self.workflow,
            inputs,
            all_slots,
            memory=self._memory,
            branch_index=self._branch_index,
        )
