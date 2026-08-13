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

"""Immutable Workflow plans and their execution records."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

from alphaapollo.reasoning.runtime import AgentResult
from alphaapollo.reasoning.verification import VerificationResult
from alphaapollo.workflows.config import (
    RoleConfig,
    StepConfig,
    TransitionConfig,
    WorkflowConfig,
)

__all__ = [
    "StepResult",
    "Workflow",
    "WorkflowInput",
    "WorkflowResult",
]

WorkflowStepOutput = AgentResult | VerificationResult


@dataclass(frozen=True, slots=True)
class Workflow:
    """A validated topology with immutable, indexed lookup tables."""

    config: WorkflowConfig
    _steps: Mapping[str, StepConfig] = field(init=False, repr=False, compare=False)
    _roles: Mapping[str, RoleConfig] = field(init=False, repr=False, compare=False)
    _transitions: Mapping[str, tuple[tuple[int, TransitionConfig], ...]] = field(
        init=False, repr=False, compare=False
    )
    _output_step_id: str = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.config, WorkflowConfig):
            raise TypeError("config must be a WorkflowConfig")
        steps = MappingProxyType({step.id: step for step in self.config.steps})
        roles = MappingProxyType({role.id: role for role in self.config.roles})
        outgoing: dict[str, list[tuple[int, TransitionConfig]]] = {
            step.id: [] for step in self.config.steps
        }
        for index, transition in enumerate(self.config.transitions):
            outgoing[transition.source].append((index, transition))
        transitions = MappingProxyType(
            {step_id: tuple(values) for step_id, values in outgoing.items()}
        )
        output_step_id = next(step.id for step in self.config.steps if step.output)
        object.__setattr__(self, "_steps", steps)
        object.__setattr__(self, "_roles", roles)
        object.__setattr__(self, "_transitions", transitions)
        object.__setattr__(self, "_output_step_id", output_step_id)

    @classmethod
    def from_config(cls, config: WorkflowConfig) -> Workflow:
        """Create an immutable execution plan from an already validated config."""

        return cls(config=config)

    @property
    def name(self) -> str:
        return self.config.name

    @property
    def entry_step(self) -> str:
        return self.config.entry_step

    @property
    def output_step_id(self) -> str:
        return self._output_step_id

    @property
    def ensemble_replicas(self) -> int:
        return self.config.ensemble.replicas if self.config.ensemble is not None else 1

    @property
    def is_static_dag(self) -> bool:
        """Whether steps are scheduled from explicit dependency edges."""

        return any(step.depends_on or step.retry is not None for step in self.config.steps)

    @property
    def execution_limit(self) -> int:
        """A defensive cap implied solely by the finite declarative graph."""

        loop_budget = sum(transition.max_iterations or 0 for transition in self.config.transitions)
        loop_budget += sum(
            step.retry.max_iterations * len(self.config.steps)
            for step in self.config.steps
            if step.retry is not None
        )
        return len(self.config.steps) * (loop_budget + 1)

    def get_step(self, step_id: str) -> StepConfig:
        """Return a step or raise a useful error for an unknown id."""

        try:
            return self._steps[step_id]
        except KeyError as exc:
            raise KeyError(f"unknown workflow step {step_id!r}") from exc

    def get_role(self, role_id: str) -> RoleConfig:
        """Return the immutable role record referenced by a step."""

        try:
            return self._roles[role_id]
        except KeyError as exc:
            raise KeyError(f"unknown workflow role {role_id!r}") from exc

    def transitions_from(self, step_id: str) -> tuple[tuple[int, TransitionConfig], ...]:
        """Return ordered ``(config index, transition)`` pairs."""

        try:
            return self._transitions[step_id]
        except KeyError as exc:
            raise KeyError(f"unknown workflow step {step_id!r}") from exc


@dataclass(frozen=True, slots=True)
class WorkflowInput:
    """The GT-free data visible to one Workflow execution."""

    input_id: str
    problem: str
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.input_id, str) or not self.input_id.strip():
            raise ValueError("input_id must be a non-empty string")
        if not isinstance(self.problem, str) or not self.problem.strip():
            raise ValueError("problem must be a non-empty string")
        if not isinstance(self.metadata, Mapping):
            raise TypeError("metadata must be a mapping")
        object.__setattr__(self, "metadata", _freeze_mapping(self.metadata))


@dataclass(frozen=True, slots=True)
class StepResult:
    """One Workflow node outcome without a duplicate output wrapper."""

    input_id: str
    step_id: str
    role: str
    iteration: int
    branch_index: int
    output: WorkflowStepOutput

    def __post_init__(self) -> None:
        for name in ("input_id", "step_id", "role"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
        if isinstance(self.iteration, bool) or not isinstance(self.iteration, int):
            raise TypeError("iteration must be an int")
        if self.iteration < 1:
            raise ValueError("iteration must be at least one")
        if isinstance(self.branch_index, bool) or not isinstance(self.branch_index, int):
            raise TypeError("branch_index must be an int")
        if self.branch_index < 0:
            raise ValueError("branch_index must be non-negative")
        if not isinstance(self.output, (AgentResult, VerificationResult)):
            raise TypeError("output must be an AgentResult or VerificationResult")


@dataclass(frozen=True, slots=True)
class WorkflowResult:
    """Stable orchestration output plus all child trajectory-bearing results.

    ``steps`` directly retains every :class:`AgentResult`; each AgentResult owns
    its complete trajectory.  ``trajectory_refs`` contains the corresponding
    stable task ids until Common defines a persistent canonical reference type.
    """

    input_id: str
    workflow_name: str
    steps: tuple[StepResult, ...]
    output: WorkflowStepOutput | None
    selected_step_id: str | None
    selected_branch_index: int | None
    status: str
    trajectory_refs: tuple[str, ...] = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.input_id, str) or not self.input_id.strip():
            raise ValueError("input_id must be a non-empty string")
        if not isinstance(self.workflow_name, str) or not self.workflow_name.strip():
            raise ValueError("workflow_name must be a non-empty string")
        object.__setattr__(self, "steps", tuple(self.steps))
        if not all(isinstance(step, StepResult) for step in self.steps):
            raise TypeError("steps must contain only StepResult records")
        if self.output is not None and not isinstance(
            self.output, (AgentResult, VerificationResult)
        ):
            raise TypeError("output must be an AgentResult, VerificationResult, or None")
        if self.status not in {"completed", "incomplete"}:
            raise ValueError("status must be 'completed' or 'incomplete'")
        if self.status == "completed" and self.output is None:
            raise ValueError("a completed WorkflowResult requires output")
        if self.output is None and (
            self.selected_step_id is not None or self.selected_branch_index is not None
        ):
            raise ValueError("an output-less result cannot declare a selected step or branch")
        object.__setattr__(self, "trajectory_refs", _child_trajectory_refs(self.steps))


def _freeze_mapping(value: Mapping[str, Any]) -> Mapping[str, Any]:
    return MappingProxyType({str(key): _freeze_value(item) for key, item in value.items()})


def _freeze_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return _freeze_mapping(value)
    if isinstance(value, list | tuple):
        return tuple(_freeze_value(item) for item in value)
    if isinstance(value, set | frozenset):
        return frozenset(_freeze_value(item) for item in value)
    return value


def _child_trajectory_refs(steps: tuple[StepResult, ...]) -> tuple[str, ...]:
    refs: list[str] = []
    seen: set[str] = set()
    for step in steps:
        result = step.output if isinstance(step.output, AgentResult) else step.output.agent_result
        if result is not None and result.task_id not in seen:
            refs.append(result.task_id)
            seen.add(result.task_id)
    return tuple(refs)
