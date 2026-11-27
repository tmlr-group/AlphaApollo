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

"""Execution slot state, error contract, input validation, and invocation coordinates."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType

from alphaapollo.reasoning.agents import AgentResult
from alphaapollo.records._json import _thaw_json
from alphaapollo.records.workflow.models import (
    StepResult,
    WorkflowInput,
    WorkflowStepOutput,
)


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
    stopped_early: bool = False
    named_inputs: dict[str, AgentResult] | None = None

    @property
    def key(self) -> tuple[int, int]:
        """The slot's identity in a batch: one branch of one input.

        Scheduling matches a group's outputs back to its slots by this value
        rather than by object identity, so the match survives a slot being
        rebuilt (a frozen record replaced rather than mutated) instead of
        depending on every slot staying alive for the whole run.
        """

        return (self.input_index, self.branch_index)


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
        **_thaw_json(slot.workflow_input.metadata),
        "workflow_input_id": slot.workflow_input.input_id,
        "workflow_name": workflow_name,
        "workflow_step_id": step_id,
        "branch_index": slot.branch_index,
        "iteration": iteration,
    }
