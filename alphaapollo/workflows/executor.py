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

"""Generic batched interpreter for the strict Workflow configuration DSL."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType

from alphaapollo.reasoning.runtime import AgentResult, AgentRuntime, AgentTask
from alphaapollo.reasoning.verification import (
    VerificationRequest,
    VerificationResult,
    Verifier,
)
from alphaapollo.workflows.ensemble import select_result
from alphaapollo.workflows.workflow import (
    StepResult,
    Workflow,
    WorkflowInput,
    WorkflowResult,
    WorkflowStepOutput,
)

__all__ = ["WorkflowExecutionError", "WorkflowExecutor"]


class WorkflowExecutionError(RuntimeError):
    """A configured resource violated its ordered batch contract."""


@dataclass(slots=True)
class _ExecutionSlot:
    input_index: int
    workflow_input: WorkflowInput
    branch_index: int
    current_step: str
    history: list[StepResult] = field(default_factory=list)
    step_counts: dict[str, int] = field(default_factory=dict)
    transition_counts: dict[int, int] = field(default_factory=dict)
    executions: int = 0
    output: WorkflowStepOutput | None = None
    completed: bool = False


@dataclass(slots=True)
class _DagSlot:
    input_index: int
    workflow_input: WorkflowInput
    branch_index: int
    history: list[StepResult] = field(default_factory=list)
    latest: dict[str, StepResult] = field(default_factory=dict)
    step_counts: dict[str, int] = field(default_factory=dict)
    retry_counts: dict[str, int] = field(default_factory=dict)
    executions: int = 0
    completed: bool = False


class WorkflowExecutor:
    """Interpret one immutable plan over injected Runtime and Verifier registries.

    Every scheduling round groups slots by the exact same step and resource
    target.  Each group is sent through exactly one ``run_batch`` or
    ``verify_batch`` call, and the returned positions are matched back without
    sorting.  Workflow input order is restored when results are assembled.
    """

    def __init__(
        self,
        workflow: Workflow,
        runtimes: Mapping[str, AgentRuntime],
        verifiers: Mapping[str, Verifier],
    ) -> None:
        if not isinstance(workflow, Workflow):
            raise TypeError("workflow must be a Workflow")
        self.workflow = workflow
        self._runtimes = _validate_registry(runtimes, "runtimes", "run_batch")
        self._verifiers = _validate_registry(verifiers, "verifiers", "verify_batch")
        self._validate_targets()

    def run(self, workflow_input: WorkflowInput) -> WorkflowResult:
        """Execute one input through the same batch-first code path."""

        if not isinstance(workflow_input, WorkflowInput):
            raise TypeError("workflow_input must be a WorkflowInput")
        return self.run_batch((workflow_input,))[0]

    def run_batch(self, inputs: Sequence[WorkflowInput]) -> list[WorkflowResult]:
        """Execute inputs while batching slots at identical Workflow steps."""

        materialized = _coerce_inputs(inputs)
        if not materialized:
            return []
        _validate_unique_input_ids(materialized)
        if self.workflow.is_static_dag:
            return self._run_static_dag(materialized)

        active = [
            _ExecutionSlot(
                input_index=input_index,
                workflow_input=workflow_input,
                branch_index=branch_index,
                current_step=self.workflow.entry_step,
            )
            for input_index, workflow_input in enumerate(materialized)
            for branch_index in range(self.workflow.ensemble_replicas)
        ]
        all_slots = tuple(active)

        while active:
            grouped: dict[tuple[str, str, str], list[_ExecutionSlot]] = {}
            for slot in active:
                step = self.workflow.get_step(slot.current_step)
                role = self.workflow.get_role(step.role)
                grouped.setdefault((step.kind, step.id, role.target), []).append(slot)

            produced: dict[int, WorkflowStepOutput] = {}
            for (kind, _step_id, target), slots in grouped.items():
                if kind == "agent":
                    outputs = self._run_agent_group(target, slots)
                else:
                    outputs = self._run_verifier_group(target, slots)
                for slot, output in zip(slots, outputs, strict=True):
                    produced[id(slot)] = output

            next_active: list[_ExecutionSlot] = []
            for slot in active:
                self._record_and_advance(slot, produced[id(slot)])
                if not slot.completed:
                    next_active.append(slot)
            active = next_active

        return self._assemble_results(materialized, all_slots)

    def _run_static_dag(self, inputs: Sequence[WorkflowInput]) -> list[WorkflowResult]:
        """Execute a finite dependency graph with optional bounded verifier replay."""

        active = [
            _DagSlot(
                input_index=input_index,
                workflow_input=workflow_input,
                branch_index=branch_index,
            )
            for input_index, workflow_input in enumerate(inputs)
            for branch_index in range(self.workflow.ensemble_replicas)
        ]
        all_slots = tuple(active)
        while active:
            grouped: dict[tuple[str, str, str], list[_DagSlot]] = {}
            for slot in active:
                for step in self.workflow.config.steps:
                    if step.id in slot.latest:
                        continue
                    if all(dependency in slot.latest for dependency in step.depends_on):
                        role = self.workflow.get_role(step.role)
                        grouped.setdefault((step.kind, step.id, role.target), []).append(slot)
            if not grouped:
                pending = sorted(
                    step.id
                    for slot in active
                    for step in self.workflow.config.steps
                    if step.id not in slot.latest
                )
                raise WorkflowExecutionError(
                    f"static DAG made no progress; pending steps: {pending}"
                )

            produced: dict[tuple[int, str], WorkflowStepOutput] = {}
            for (kind, step_id, target), slots in grouped.items():
                if kind == "agent":
                    outputs = self._run_dag_agent_group(step_id, target, slots)
                else:
                    outputs = self._run_dag_verifier_group(step_id, target, slots)
                for slot, output in zip(slots, outputs, strict=True):
                    produced[(id(slot), step_id)] = output

            for (_kind, step_id, _target), slots in grouped.items():
                for slot in slots:
                    self._record_dag_step(slot, step_id, produced[(id(slot), step_id)])
            # A scheduling wave is atomic: every output was computed from the
            # same pre-wave snapshot, so persist the complete wave before a
            # failed verifier invalidates replay targets and their descendants.
            # Otherwise a sibling produced in this wave could be written back
            # after invalidation and survive with stale input.
            for (_kind, step_id, _target), slots in grouped.items():
                for slot in slots:
                    self._apply_dag_retry(slot, step_id, produced[(id(slot), step_id)])
            output_step = self.workflow.output_step_id
            for slot in active:
                slot.completed = output_step in slot.latest
            active = [slot for slot in active if not slot.completed]
        return self._assemble_dag_results(inputs, all_slots)

    def _run_dag_agent_group(
        self, step_id: str, target: str, slots: Sequence[_DagSlot]
    ) -> list[AgentResult]:
        runtime = self._runtimes[target]
        tasks = [self._dag_agent_task(slot, step_id) for slot in slots]
        outputs = runtime.run_batch(tasks)
        if not isinstance(outputs, list) or len(outputs) != len(tasks):
            count = len(outputs) if isinstance(outputs, list) else "non-list"
            raise WorkflowExecutionError(
                f"runtime {target!r}.run_batch() returned {count} results for {len(tasks)} tasks"
            )
        for index, (task, output) in enumerate(zip(tasks, outputs, strict=True)):
            if not isinstance(output, AgentResult) or output.task_id != task.task_id:
                raise WorkflowExecutionError(
                    f"runtime {target!r} returned an invalid result at index {index}"
                )
        return outputs

    def _run_dag_verifier_group(
        self, step_id: str, target: str, slots: Sequence[_DagSlot]
    ) -> list[VerificationResult]:
        verifier = self._verifiers[target]
        requests = [self._dag_verification_request(slot, step_id) for slot in slots]
        outputs = verifier.verify_batch(requests)
        if not isinstance(outputs, list) or len(outputs) != len(requests):
            count = len(outputs) if isinstance(outputs, list) else "non-list"
            raise WorkflowExecutionError(
                f"verifier {target!r}.verify_batch() returned {count} results for "
                f"{len(requests)} requests"
            )
        for index, (request, output) in enumerate(zip(requests, outputs, strict=True)):
            if (
                not isinstance(output, VerificationResult)
                or output.request_id != request.request_id
            ):
                raise WorkflowExecutionError(
                    f"verifier {target!r} returned an invalid result at index {index}"
                )
        return outputs

    def _dag_agent_task(self, slot: _DagSlot, step_id: str) -> AgentTask:
        step = self.workflow.get_step(step_id)
        role = self.workflow.get_role(step.role)
        iteration = slot.step_counts.get(step.id, 0) + 1
        task_id = _dag_invocation_id(slot, step.id, iteration)
        template = step.input_template or role.input_template or "{problem}"
        return AgentTask(
            task_id=task_id,
            system=role.system_prompt,
            prompt=_render_dag_template(
                template,
                slot=slot,
                step_id=step.id,
                dependencies=step.depends_on,
                candidate_from=step.candidate_from,
                iteration=iteration,
                request_id=task_id,
                role_id=role.id,
                model=role.model,
                tools=role.tools,
            ),
            model=role.model,
            tools=role.tools,
            metadata=_dag_invocation_metadata(slot, step.id, iteration, self.workflow.name),
        )

    def _dag_verification_request(self, slot: _DagSlot, step_id: str) -> VerificationRequest:
        step = self.workflow.get_step(step_id)
        iteration = slot.step_counts.get(step.id, 0) + 1
        request_id = _dag_invocation_id(slot, step.id, iteration)
        candidate_from = step.candidate_from or next(
            (
                dependency
                for dependency in reversed(step.depends_on)
                if isinstance(slot.latest[dependency].output, AgentResult)
            ),
            None,
        )
        if candidate_from is None:
            raise WorkflowExecutionError(
                f"verifier step {step.id!r} has no agent dependency to verify"
            )
        return VerificationRequest(
            request_id=request_id,
            problem=slot.workflow_input.problem,
            candidate=_dag_output_text(slot, candidate_from),
            metadata=_dag_invocation_metadata(slot, step.id, iteration, self.workflow.name),
        )

    def _record_dag_step(self, slot: _DagSlot, step_id: str, output: WorkflowStepOutput) -> None:
        step = self.workflow.get_step(step_id)
        iteration = slot.step_counts.get(step.id, 0) + 1
        slot.step_counts[step.id] = iteration
        slot.executions += 1
        if slot.executions > self.workflow.execution_limit:
            raise WorkflowExecutionError("static DAG exceeded its validated execution bound")
        result = StepResult(
            input_id=slot.workflow_input.input_id,
            step_id=step.id,
            role=step.role,
            iteration=iteration,
            branch_index=slot.branch_index,
            output=output,
        )
        slot.history.append(result)
        slot.latest[step.id] = result

    def _apply_dag_retry(self, slot: _DagSlot, step_id: str, output: WorkflowStepOutput) -> None:
        step = self.workflow.get_step(step_id)
        current = slot.latest.get(step.id)
        if current is None or current.output is not output:
            return
        if isinstance(output, VerificationResult) and output.verdict != "pass" and step.retry:
            retries = slot.retry_counts.get(step.id, 0)
            if retries < step.retry.max_iterations:
                slot.retry_counts[step.id] = retries + 1
                self._invalidate_dag_replay(slot, step.id, step.retry.steps)

    def _invalidate_dag_replay(
        self, slot: _DagSlot, verifier_id: str, retry_steps: Sequence[str]
    ) -> None:
        invalid = set(retry_steps)
        changed = True
        while changed:
            changed = False
            for step in self.workflow.config.steps:
                if step.id == verifier_id or any(dep in invalid for dep in step.depends_on):
                    if step.id not in invalid:
                        invalid.add(step.id)
                        changed = True
        for identifier in invalid:
            slot.latest.pop(identifier, None)

    def _assemble_dag_results(
        self, inputs: Sequence[WorkflowInput], slots: Sequence[_DagSlot]
    ) -> list[WorkflowResult]:
        by_input: list[list[_DagSlot]] = [[] for _ in inputs]
        for slot in slots:
            by_input[slot.input_index].append(slot)
        assembled: list[WorkflowResult] = []
        for workflow_input, branches in zip(inputs, by_input, strict=True):
            branches.sort(key=lambda branch: branch.branch_index)
            output_step = self.workflow.output_step_id
            candidates = [branch.latest[output_step].output for branch in branches]
            strategy = (
                self.workflow.config.ensemble.strategy
                if self.workflow.config.ensemble is not None
                else "first"
            )
            selected = select_result(candidates, strategy=strategy)
            selected_branch = next(
                branch.branch_index
                for branch in branches
                if branch.latest[output_step].output is selected
            )
            assembled.append(
                WorkflowResult(
                    input_id=workflow_input.input_id,
                    workflow_name=self.workflow.name,
                    steps=tuple(result for branch in branches for result in branch.history),
                    output=selected,
                    selected_step_id=output_step,
                    selected_branch_index=selected_branch,
                    status="completed",
                )
            )
        return assembled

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
        requests = [self._verification_request(slot) for slot in slots]
        outputs = verifier.verify_batch(requests)
        if not isinstance(outputs, list):
            raise WorkflowExecutionError(f"verifier {target!r}.verify_batch() must return a list")
        if len(outputs) != len(requests):
            raise WorkflowExecutionError(
                f"verifier {target!r}.verify_batch() returned {len(outputs)} results for "
                f"{len(requests)} requests"
            )
        for index, (request, output) in enumerate(zip(requests, outputs, strict=True)):
            if not isinstance(output, VerificationResult):
                raise WorkflowExecutionError(
                    f"verifier {target!r} result {index} is not a VerificationResult"
                )
            if output.request_id != request.request_id:
                raise WorkflowExecutionError(
                    f"verifier {target!r} changed request identity at index {index}: "
                    f"expected {request.request_id!r}, got {output.request_id!r}"
                )
        return outputs

    def _agent_task(self, slot: _ExecutionSlot) -> AgentTask:
        step = self.workflow.get_step(slot.current_step)
        role = self.workflow.get_role(step.role)
        iteration = slot.step_counts.get(step.id, 0) + 1
        task_id = _invocation_id(slot, step.id, iteration)
        metadata = _invocation_metadata(slot, step.id, iteration, self.workflow.name)
        metadata.update(
            {
                "role": role.id,
            }
        )
        template = step.input_template or role.input_template or "{problem}"
        return AgentTask(
            task_id=task_id,
            system=role.system_prompt,
            prompt=_render_template(
                template,
                slot=slot,
                candidate_from=step.candidate_from,
                iteration=iteration,
                request_id=task_id,
                role_id=role.id,
                model=role.model,
                tools=role.tools,
            ),
            model=role.model,
            tools=role.tools,
            metadata=metadata,
        )

    def _verification_request(self, slot: _ExecutionSlot) -> VerificationRequest:
        step = self.workflow.get_step(slot.current_step)
        iteration = slot.step_counts.get(step.id, 0) + 1
        request_id = _invocation_id(slot, step.id, iteration)
        return VerificationRequest(
            request_id=request_id,
            problem=slot.workflow_input.problem,
            candidate=_candidate_text(slot, step.candidate_from),
            metadata=_invocation_metadata(slot, step.id, iteration, self.workflow.name),
        )

    def _record_and_advance(
        self,
        slot: _ExecutionSlot,
        output: WorkflowStepOutput,
    ) -> None:
        step = self.workflow.get_step(slot.current_step)
        iteration = slot.step_counts.get(step.id, 0) + 1
        slot.step_counts[step.id] = iteration
        slot.executions += 1
        if slot.executions > self.workflow.execution_limit:
            raise WorkflowExecutionError(
                f"workflow execution exceeded its static bound for input "
                f"{slot.workflow_input.input_id!r}, branch {slot.branch_index}"
            )
        slot.history.append(
            StepResult(
                input_id=slot.workflow_input.input_id,
                step_id=step.id,
                role=step.role,
                iteration=iteration,
                branch_index=slot.branch_index,
                output=output,
            )
        )

        if step.output:
            slot.output = output
            slot.completed = True
            return

        transition = self._select_transition(slot, output)
        if transition is None:
            slot.completed = True
            return
        transition_index, target = transition
        slot.transition_counts[transition_index] = (
            slot.transition_counts.get(transition_index, 0) + 1
        )
        if target is None:
            slot.completed = True
            return
        slot.current_step = target

    def _select_transition(
        self,
        slot: _ExecutionSlot,
        output: WorkflowStepOutput,
    ) -> tuple[int, str | None] | None:
        for index, transition in self.workflow.transitions_from(slot.current_step):
            if transition.max_iterations is not None and (
                slot.transition_counts.get(index, 0) >= transition.max_iterations
            ):
                continue
            if _condition_matches(transition.condition, output):
                return index, transition.target
        return None

    def _assemble_results(
        self,
        inputs: Sequence[WorkflowInput],
        all_slots: Sequence[_ExecutionSlot],
    ) -> list[WorkflowResult]:
        by_input: list[list[_ExecutionSlot]] = [[] for _ in inputs]
        for slot in all_slots:
            by_input[slot.input_index].append(slot)

        assembled: list[WorkflowResult] = []
        for workflow_input, slots in zip(inputs, by_input, strict=True):
            slots.sort(key=lambda slot: slot.branch_index)
            outputs = [slot.output for slot in slots if slot.output is not None]
            selected: WorkflowStepOutput | None = None
            selected_branch: int | None = None
            if outputs:
                strategy = (
                    self.workflow.config.ensemble.strategy
                    if self.workflow.config.ensemble is not None
                    else "first"
                )
                selected = select_result(outputs, strategy=strategy)
                selected_branch = next(
                    slot.branch_index for slot in slots if slot.output is selected
                )
            steps = tuple(step for slot in slots for step in slot.history)
            completed = len(outputs) == len(slots)
            assembled.append(
                WorkflowResult(
                    input_id=workflow_input.input_id,
                    workflow_name=self.workflow.name,
                    steps=steps,
                    output=selected,
                    selected_step_id=(
                        self.workflow.output_step_id if selected is not None else None
                    ),
                    selected_branch_index=selected_branch,
                    status="completed" if completed else "incomplete",
                )
            )
        return assembled


def _validate_registry(
    value: Mapping[str, object],
    where: str,
    method: str,
) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{where} must be a mapping")
    copied: dict[str, object] = {}
    for name, resource in value.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"{where} keys must be non-empty strings")
        operation = getattr(resource, method, None)
        if operation is None or not callable(operation):
            raise TypeError(f"{where}[{name!r}] must provide {method}()")
        copied[name] = resource
    return MappingProxyType(copied)


def _coerce_inputs(inputs: Sequence[WorkflowInput]) -> tuple[WorkflowInput, ...]:
    if isinstance(inputs, (str, bytes)) or not isinstance(inputs, Sequence):
        raise TypeError("inputs must be a sequence of WorkflowInput objects")
    materialized = tuple(inputs)
    for index, workflow_input in enumerate(materialized):
        if not isinstance(workflow_input, WorkflowInput):
            raise TypeError(f"inputs[{index}] must be a WorkflowInput")
    return materialized


def _validate_unique_input_ids(inputs: Sequence[WorkflowInput]) -> None:
    seen: set[str] = set()
    for workflow_input in inputs:
        if workflow_input.input_id in seen:
            raise ValueError(f"duplicate WorkflowInput id {workflow_input.input_id!r}")
        seen.add(workflow_input.input_id)


def _invocation_id(slot: _ExecutionSlot, step_id: str, iteration: int) -> str:
    return (
        f"{slot.workflow_input.input_id}:branch-{slot.branch_index}:{step_id}:iteration-{iteration}"
    )


def _invocation_metadata(
    slot: _ExecutionSlot,
    step_id: str,
    iteration: int,
    workflow_name: str,
) -> dict[str, object]:
    return {
        **dict(slot.workflow_input.metadata),
        "workflow_input_id": slot.workflow_input.input_id,
        "workflow_name": workflow_name,
        "workflow_step_id": step_id,
        "branch_index": slot.branch_index,
        "iteration": iteration,
    }


def _dag_invocation_id(slot: _DagSlot, step_id: str, iteration: int) -> str:
    return (
        f"{slot.workflow_input.input_id}:branch-{slot.branch_index}:{step_id}:iteration-{iteration}"
    )


def _dag_invocation_metadata(
    slot: _DagSlot,
    step_id: str,
    iteration: int,
    workflow_name: str,
) -> dict[str, object]:
    return {
        **dict(slot.workflow_input.metadata),
        "workflow_input_id": slot.workflow_input.input_id,
        "workflow_name": workflow_name,
        "workflow_step_id": step_id,
        "branch_index": slot.branch_index,
        "iteration": iteration,
    }


def _dag_output_text(slot: _DagSlot, step_id: str) -> str:
    try:
        return _output_text(slot.latest[step_id].output)
    except KeyError as exc:
        raise WorkflowExecutionError(f"DAG dependency {step_id!r} has not completed") from exc


def _render_dag_template(
    template: str,
    *,
    slot: _DagSlot,
    step_id: str,
    dependencies: Sequence[str],
    candidate_from: str | None,
    iteration: int,
    request_id: str,
    role_id: str,
    model: str | None,
    tools: Sequence[str],
) -> str:
    step_outputs = {dependency: _dag_output_text(slot, dependency) for dependency in dependencies}
    # ``latest`` is intentionally invalidated before a replay.  History is the
    # durable per-attempt record, so it is the authoritative source for the
    # previous output of this exact step.
    previous = next(
        (result.output for result in reversed(slot.history) if result.step_id == step_id),
        None,
    )
    values = {
        "branch_index": str(slot.branch_index),
        "candidate": (
            _dag_output_text(slot, candidate_from)
            if candidate_from is not None
            else next(reversed(step_outputs.values()), slot.workflow_input.problem)
        ),
        "feedback": next(
            (
                result.output.feedback
                for result in reversed(slot.history)
                if isinstance(result.output, VerificationResult)
            ),
            "",
        ),
        "input_id": slot.workflow_input.input_id,
        "iteration": str(iteration),
        "metadata": json.dumps(
            dict(slot.workflow_input.metadata), ensure_ascii=False, sort_keys=True
        ),
        "model": model or "",
        "previous_output": _output_text(previous),
        "problem": slot.workflow_input.problem,
        "request_id": request_id,
        "role": role_id,
        "tools": json.dumps(tuple(tools), ensure_ascii=False),
        "upstream_outputs": json.dumps(step_outputs, ensure_ascii=False, sort_keys=True),
        "upstream_text": "\n\n".join(
            f"[{identifier}]\n{text}" for identifier, text in step_outputs.items()
        ),
    }
    try:
        return template.format_map(values)
    except (KeyError, ValueError) as exc:
        raise WorkflowExecutionError(f"could not render DAG step template: {exc}") from exc


def _render_template(
    template: str,
    *,
    slot: _ExecutionSlot,
    candidate_from: str | None,
    iteration: int,
    request_id: str,
    role_id: str,
    model: str | None,
    tools: Sequence[str],
) -> str:
    previous = slot.history[-1].output if slot.history else None
    values = {
        "branch_index": str(slot.branch_index),
        "candidate": _candidate_text(slot, candidate_from),
        "feedback": _latest_feedback(slot),
        "input_id": slot.workflow_input.input_id,
        "iteration": str(iteration),
        "metadata": json.dumps(
            dict(slot.workflow_input.metadata), ensure_ascii=False, sort_keys=True
        ),
        "model": model or "",
        "previous_output": _output_text(previous),
        "problem": slot.workflow_input.problem,
        "request_id": request_id,
        "role": role_id,
        "tools": json.dumps(tuple(tools), ensure_ascii=False),
    }
    try:
        return template.format_map(values)
    except (KeyError, ValueError) as exc:  # Config validates templates; keep a clear guard.
        raise WorkflowExecutionError(f"could not render step template: {exc}") from exc


def _candidate_text(slot: _ExecutionSlot, candidate_from: str | None) -> str:
    if candidate_from is not None:
        for result in reversed(slot.history):
            if result.step_id == candidate_from:
                if not isinstance(result.output, AgentResult):
                    raise WorkflowExecutionError(
                        f"candidate source {candidate_from!r} did not produce AgentResult"
                    )
                return result.output.final_text
        raise WorkflowExecutionError(
            f"candidate source {candidate_from!r} has not run on input "
            f"{slot.workflow_input.input_id!r}, branch {slot.branch_index}"
        )
    for result in reversed(slot.history):
        if isinstance(result.output, AgentResult):
            return result.output.final_text
    return slot.workflow_input.problem


def _latest_feedback(slot: _ExecutionSlot) -> str:
    for result in reversed(slot.history):
        if isinstance(result.output, VerificationResult):
            return result.output.feedback
    return ""


def _output_text(output: WorkflowStepOutput | None) -> str:
    if output is None:
        return ""
    if isinstance(output, AgentResult):
        return output.final_text
    return output.feedback


def _condition_matches(condition: str, output: WorkflowStepOutput) -> bool:
    if condition == "always":
        return True
    if not isinstance(output, VerificationResult):
        return False
    verdict = output.verdict
    if condition == "passed":
        return verdict == "pass"
    if condition == "failed":
        return verdict == "fail"
    if condition == "inconclusive":
        return verdict == "inconclusive"
    if condition == "not_passed":
        return verdict != "pass"
    return False
