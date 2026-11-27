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

"""Memory recovery, step transition advancement, provenance, and result assembly."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

from alphaapollo.reasoning.agents import AgentResult
from alphaapollo.reasoning.verification import VerificationResult
from alphaapollo.records.workflow.models import (
    StepResult,
    WorkflowInput,
    WorkflowResult,
    WorkflowResumeStep,
    WorkflowStepOutput,
)
from alphaapollo.workflows._executor.state import (
    WorkflowExecutionError,
    _ExecutionSlot,
    _invocation_id,
)
from alphaapollo.workflows.graph import (
    condition_matches as _graph_condition_matches,
)
from alphaapollo.workflows.graph import (
    select_transition as _graph_select_transition,
)
from alphaapollo.workflows.plans import WorkflowPlan
from alphaapollo.workflows.selection import select_result

if TYPE_CHECKING:
    from alphaapollo.workflows.memory import WorkflowMemorySession


def _condition_matches(condition: str, output: WorkflowStepOutput) -> bool:
    outcome = "agent" if isinstance(output, AgentResult) else output.verdict
    return _graph_condition_matches(condition, outcome)


def _select_transition(
    workflow: WorkflowPlan,
    slot: _ExecutionSlot,
    output: WorkflowStepOutput,
) -> tuple[int, str | None] | None:
    outcome = "agent" if isinstance(output, AgentResult) else output.verdict
    selected = _graph_select_transition(
        workflow.transitions_from(slot.current_step),
        slot.transition_counts,
        outcome,
    )
    return None if selected is None else (selected[0], selected[1].target)


def _memory_complete(
    memory: WorkflowMemorySession,
    slot: _ExecutionSlot,
) -> bool:
    complete = memory.is_complete(
        slot.workflow_input,
        branch_index=slot.branch_index,
    )
    if not isinstance(complete, bool):
        raise WorkflowExecutionError("workflow memory is_complete() must return a bool")
    return complete


def _record_memory_provenance(
    memory: WorkflowMemorySession,
    workflow: WorkflowPlan,
    slot: _ExecutionSlot,
) -> None:
    """Add newly exposed memory-owned executions to the branch history."""

    provenance = memory.provenance_steps(
        slot.workflow_input,
        branch_index=slot.branch_index,
    )
    slot.history.extend(
        _validated_memory_provenance(
            provenance,
            history=slot.history,
            workflow=workflow,
            workflow_input=slot.workflow_input,
            branch_index=slot.branch_index,
        )
    )


def _restore_memory_execution(
    memory: WorkflowMemorySession,
    workflow: WorkflowPlan,
    slot: _ExecutionSlot,
) -> None:
    """Replay memory-owned durable steps through the configured graph."""

    resume_steps = getattr(memory, "resume_steps", None)
    if resume_steps is None:
        return
    if not callable(resume_steps):
        raise WorkflowExecutionError("workflow memory resume_steps must be callable")
    recovered = resume_steps(
        slot.workflow_input,
        branch_index=slot.branch_index,
    )
    if not isinstance(recovered, tuple) or not all(
        isinstance(item, WorkflowResumeStep) for item in recovered
    ):
        raise WorkflowExecutionError(
            "workflow memory resume_steps() must return a tuple of WorkflowResumeStep records"
        )
    if not recovered:
        return

    _record_memory_provenance(memory, workflow, slot)
    for index, item in enumerate(recovered):
        if slot.completed:
            raise WorkflowExecutionError(
                "workflow memory resume steps continue after a terminal Workflow state"
            )
        step = workflow.get_step(slot.current_step)
        if item.step_id != step.id:
            raise WorkflowExecutionError(
                "workflow memory resume step does not match the configured Workflow cursor"
            )
        iteration = slot.step_counts.get(step.id, 0) + 1
        if item.iteration != iteration:
            raise WorkflowExecutionError(
                "workflow memory resume step has a non-contiguous iteration"
            )
        if step.kind != "agent":
            raise WorkflowExecutionError("workflow memory may resume only configured agent steps")
        expected_id = _invocation_id(slot, step.id, iteration)
        if item.output.task_id != expected_id:
            raise WorkflowExecutionError(
                "workflow memory resume output identity does not match its configured step"
            )

        slot.step_counts[step.id] = iteration
        slot.executions += 1
        if slot.executions > workflow.execution_limit:
            raise WorkflowExecutionError(
                "workflow memory resume steps exceed the Workflow execution bound"
            )
        slot.history.append(
            StepResult(
                input_id=slot.workflow_input.input_id,
                step_id=step.id,
                role=step.role,
                iteration=iteration,
                branch_index=slot.branch_index,
                output=item.output,
            )
        )

        if step.output:
            slot.output = item.output
            slot.completed = True
            continue
        if index == len(recovered) - 1 and _memory_complete(memory, slot):
            slot.output = item.output
            slot.completed = True
            continue
        transition = _select_transition(workflow, slot, item.output)
        if transition is None:
            slot.completed = True
            continue
        transition_index, target = transition
        slot.transition_counts[transition_index] = (
            slot.transition_counts.get(transition_index, 0) + 1
        )
        if target is None:
            slot.completed = True
        else:
            slot.current_step = target


def _record_and_advance(
    workflow: WorkflowPlan,
    slot: _ExecutionSlot,
    output: WorkflowStepOutput,
    *,
    record: StepResult,
    memory: WorkflowMemorySession | None,
    stop_condition: Callable[[], bool] | None,
) -> None:
    step = workflow.get_step(slot.current_step)
    iteration = slot.step_counts.get(step.id, 0) + 1
    slot.step_counts[step.id] = iteration
    slot.executions += 1
    if slot.executions > workflow.execution_limit:
        raise WorkflowExecutionError(
            f"workflow execution exceeded its static bound for input "
            f"{slot.workflow_input.input_id!r}, branch {slot.branch_index}"
        )
    slot.history.append(record)
    if memory is not None:
        memory.observe_output(
            slot.workflow_input,
            branch_index=slot.branch_index,
            step_id=step.id,
            output=output,
        )

    stopped = stop_condition is not None and stop_condition()
    if step.output or stopped:
        slot.stopped_early = stopped and not step.output
        slot.output = output
        slot.completed = True
        return

    if memory is not None and _memory_complete(memory, slot):
        slot.output = output
        slot.completed = True
        return

    transition = _select_transition(workflow, slot, output)
    if transition is None:
        slot.completed = True
        return
    transition_index, target = transition
    slot.transition_counts[transition_index] = slot.transition_counts.get(transition_index, 0) + 1
    if target is None:
        slot.completed = True
        return
    slot.current_step = target


def _assemble_results(
    workflow: WorkflowPlan,
    inputs: Sequence[WorkflowInput],
    all_slots: Sequence[_ExecutionSlot],
    *,
    memory: WorkflowMemorySession | None,
    branch_index: int | None,
) -> list[WorkflowResult]:
    by_input: list[list[_ExecutionSlot]] = [[] for _ in inputs]
    for slot in all_slots:
        by_input[slot.input_index].append(slot)

    assembled: list[WorkflowResult] = []
    for workflow_input, slots in zip(inputs, by_input, strict=True):
        slots.sort(key=lambda slot: slot.branch_index)
        finalized: list[tuple[_ExecutionSlot, WorkflowStepOutput]] = []
        for slot in slots:
            if slot.output is None:
                continue
            output: object = slot.output
            if memory is not None:
                output = memory.finalize_output(
                    workflow_input,
                    branch_index=slot.branch_index,
                    output=output,
                )
            if not isinstance(output, (AgentResult, VerificationResult)):
                raise WorkflowExecutionError(
                    "workflow memory finalizer must return an AgentResult or VerificationResult"
                )
            finalized.append((slot, output))
        outputs = [output for _slot, output in finalized]
        selected: WorkflowStepOutput | None = None
        selected_branch: int | None = None
        selected_step_id: str | None = None
        if outputs:
            strategy = "first"
            if branch_index is None and workflow.config.ensemble is not None:
                strategy = workflow.config.ensemble.strategy
            selection_key = (
                workflow.config.ensemble.selection_key
                if workflow.config.ensemble is not None
                else "exact_text"
            )
            try:
                selected = select_result(
                    outputs,
                    strategy=strategy,
                    selection_key=selection_key,
                )
            except ValueError as exc:
                raise WorkflowExecutionError(
                    f"workflow {workflow.name!r} could not select a result for "
                    f"input {workflow_input.input_id!r}: {exc}"
                ) from exc
            selected_slot = next(slot for slot, output in finalized if output is selected)
            selected_branch = selected_slot.branch_index
            selected_step_id = _source_step_id(selected_slot.history, selected)
        steps = tuple(step for slot in slots for step in slot.history)
        # Math memory may finish before the configured output node. An external
        # Episode stop retains its last output but does not complete the graph.
        completed = len(outputs) == len(slots) and not any(slot.stopped_early for slot in slots)
        assembled.append(
            WorkflowResult(
                input_id=workflow_input.input_id,
                workflow_name=workflow.name,
                steps=steps,
                output=selected,
                selected_step_id=selected_step_id,
                selected_branch_index=selected_branch,
                status="completed" if completed else "incomplete",
            )
        )
    return assembled


def _validated_memory_provenance(
    value: object,
    *,
    history: Sequence[StepResult],
    workflow: WorkflowPlan,
    workflow_input: WorkflowInput,
    branch_index: int,
) -> tuple[StepResult, ...]:
    """Validate memory-owned execution evidence before adding it to history."""

    if not isinstance(value, tuple):
        raise WorkflowExecutionError(
            "workflow memory provenance_steps() must return a tuple of StepResult records"
        )
    if not all(isinstance(step, StepResult) for step in value):
        raise WorkflowExecutionError(
            "workflow memory provenance_steps() must return only StepResult records"
        )

    configured_step_ids = {step.id for step in workflow.config.steps}
    steps_by_coordinate = {(step.step_id, step.iteration): step for step in history}
    execution_ids = {_step_execution_identity(step) for step in history}
    new_steps: list[StepResult] = []
    for step in value:
        if step.input_id != workflow_input.input_id:
            raise WorkflowExecutionError(
                "workflow memory provenance input identity does not match its execution slot"
            )
        if step.branch_index != branch_index:
            raise WorkflowExecutionError(
                "workflow memory provenance branch identity does not match its execution slot"
            )
        if step.step_id in configured_step_ids:
            raise WorkflowExecutionError(
                "workflow memory provenance must not impersonate a configured Workflow step"
            )
        coordinate = (step.step_id, step.iteration)
        existing = steps_by_coordinate.get(coordinate)
        if existing == step:
            continue
        if existing is not None:
            raise WorkflowExecutionError(
                "workflow memory provenance contains a duplicate step execution"
            )
        execution_id = _step_execution_identity(step)
        if execution_id in execution_ids:
            raise WorkflowExecutionError(
                "workflow memory provenance contains a duplicate output identity"
            )
        steps_by_coordinate[coordinate] = step
        execution_ids.add(execution_id)
        new_steps.append(step)
    return tuple(new_steps)


def _step_execution_identity(step: StepResult) -> tuple[str, str]:
    if isinstance(step.output, AgentResult):
        return ("agent", step.output.task_id)
    return ("verification", step.output.request_id)


def _source_step_id(
    history: Sequence[StepResult],
    selected: WorkflowStepOutput,
) -> str:
    """Resolve a finalized output back to its original Workflow step.

    Memory finalizers may replace a frozen result to expose an
    Environment-projected value or select a validated memory-owned provenance
    step. Prefer object identity, then use the typed execution identity that
    survives replacement.
    """

    for step in history:
        if step.output is selected:
            return step.step_id
    if isinstance(selected, AgentResult):
        matches = [
            step.step_id
            for step in history
            if isinstance(step.output, AgentResult) and step.output.task_id == selected.task_id
        ]
    else:
        matches = [
            step.step_id
            for step in history
            if isinstance(step.output, VerificationResult)
            and step.output.request_id == selected.request_id
        ]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise WorkflowExecutionError(
            "workflow memory finalizer returned an output with ambiguous source identity"
        )
    raise WorkflowExecutionError(
        "workflow memory finalizer returned an output that does not match Workflow history"
    )
