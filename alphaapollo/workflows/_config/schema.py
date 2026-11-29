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

"""Immutable Workflow topology configuration records and graph invariants."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

from alphaapollo.prompts import PromptConfigError, resolve_prompt
from alphaapollo.records._json import ConfigError
from alphaapollo.workflows._config.primitives import (
    _AGENT_VERIFIER_OUTPUT_FORMATS,
    _ENSEMBLE_SELECTION_KEYS,
    _ENSEMBLE_STRATEGIES,
    _MAX_ENSEMBLE_REPLICAS,
    _MAX_LOOP_ITERATIONS,
    _STEP_KINDS,
    _TRANSITION_CONDITIONS,
    CONFIG_VERSION,
    _facade_override,
    _require_identifier,
    _require_int,
    _require_non_empty_string,
    _require_positive_int,
    _require_string,
    _string_tuple,
    _template_uses_inputs,
    _typed_tuple,
    _unique_by_id,
    _validate_semantic_route_reachability,
    _validate_template,
)
from alphaapollo.workflows.graph import validate_workflow_graph


@dataclass(frozen=True, slots=True)
class RoleConfig:
    """Configuration shared by steps that execute the same semantic role.

    ``target`` is a key in ``RunConfig.runtimes`` for agent steps and in
    ``RunConfig.verifiers`` for verifier steps.  Verifier prompt rendering is
    configured here so verifier implementations contain no built-in Workflow
    prompts.  A role belongs to exactly one step kind: ``output_format`` is
    meaningful only for an agent-backed verifier and deterministic verifiers
    reject all AgentVerifier-only prompt/model fields during composition.
    """

    id: str
    target: str
    system_prompt: str | None = None
    model: str | None = None
    tools: tuple[str, ...] = ()
    input_template: str | None = None
    output_format: str | None = None
    prompt_ref: str | None = None

    def __post_init__(self) -> None:
        _require_identifier(self.id, "role.id")
        _require_identifier(self.target, f"role {self.id!r}.target")
        if self.prompt_ref is not None:
            _require_non_empty_string(self.prompt_ref, f"role {self.id!r}.prompt_ref")
            try:
                prompt = resolve_prompt(self.prompt_ref)
            except PromptConfigError as exc:
                raise ConfigError(f"role {self.id!r}.prompt_ref is invalid: {exc}") from exc
            resolved_input = prompt.user_template if prompt.user_template else None
            if self.system_prompt is not None and self.system_prompt != prompt.system:
                raise ConfigError(
                    f"role {self.id!r}.system_prompt does not match {self.prompt_ref!r}"
                )
            if self.input_template is not None and self.input_template != resolved_input:
                raise ConfigError(
                    f"role {self.id!r}.input_template does not match {self.prompt_ref!r}"
                )
            object.__setattr__(self, "system_prompt", prompt.system)
            object.__setattr__(self, "input_template", resolved_input)
        if self.system_prompt is not None:
            _require_string(self.system_prompt, f"role {self.id!r}.system_prompt")
        if self.model is not None:
            _require_non_empty_string(self.model, f"role {self.id!r}.model")
        object.__setattr__(
            self,
            "tools",
            _string_tuple(self.tools, where=f"role {self.id!r}.tools", identifiers=True),
        )
        if len(set(self.tools)) != len(self.tools):
            raise ConfigError(f"role {self.id!r}.tools contains duplicate entries")
        if self.input_template is not None:
            _validate_template(self.input_template, where=f"role {self.id!r}.input_template")
        if self.output_format is not None:
            _require_non_empty_string(self.output_format, f"role {self.id!r}.output_format")
            object.__setattr__(
                self,
                "output_format",
                self.output_format.strip().lower().replace("_", "-"),
            )


@dataclass(frozen=True, slots=True)
class StepConfig:
    """One executable Workflow node."""

    id: str
    kind: str
    role: str
    input_template: str | None = None
    candidate_from: str | None = None
    output: bool = False

    def __post_init__(self) -> None:
        _require_identifier(self.id, "step.id")
        if self.kind not in _STEP_KINDS:
            raise ConfigError(
                f"step {self.id!r}.kind must be one of {sorted(_STEP_KINDS)}, got {self.kind!r}"
            )
        _require_identifier(self.role, f"step {self.id!r}.role")
        if self.input_template is not None:
            _validate_template(self.input_template, where=f"step {self.id!r}.input_template")
        if self.candidate_from is not None:
            _require_identifier(self.candidate_from, f"step {self.id!r}.candidate_from")
        if not isinstance(self.output, bool):
            raise ConfigError(f"step {self.id!r}.output must be a bool")
        if self.kind == "verifier" and self.input_template is not None:
            raise ConfigError(
                f"step {self.id!r}: verifier input_template belongs on its role so "
                "AgentVerifier receives the same validated template"
            )


@dataclass(frozen=True, slots=True)
class TransitionConfig:
    """One ordered, declarative route from a source step.

    Transitions are considered in declaration order.  A matching transition
    whose iteration budget is exhausted is skipped, which permits an explicit
    bounded retry edge followed by a terminal fallback.
    """

    source: str
    target: str | None
    condition: str = "always"
    max_iterations: int | None = None

    def __post_init__(self) -> None:
        _require_identifier(self.source, "transition.source")
        if self.target is not None:
            _require_identifier(self.target, f"transition from {self.source!r}.target")
        if self.condition not in _TRANSITION_CONDITIONS:
            raise ConfigError(
                f"transition from {self.source!r}.condition must be one of "
                f"{sorted(_TRANSITION_CONDITIONS)}, got {self.condition!r}"
            )
        if self.max_iterations is not None:
            _require_int(
                self.max_iterations,
                f"transition from {self.source!r}.max_iterations",
                minimum=1,
                maximum=_MAX_LOOP_ITERATIONS,
            )


@dataclass(frozen=True, slots=True)
class EnsembleConfig:
    """Repeat the whole topology and select one ordered branch result."""

    replicas: int
    strategy: str = "majority_vote"
    selection_key: str = "exact_text"

    def __post_init__(self) -> None:
        _require_int(
            self.replicas,
            "ensemble.replicas",
            minimum=2,
            maximum=_MAX_ENSEMBLE_REPLICAS,
        )
        if self.strategy not in _ENSEMBLE_STRATEGIES:
            raise ConfigError(
                f"ensemble.strategy must be one of {sorted(_ENSEMBLE_STRATEGIES)}, "
                f"got {self.strategy!r}"
            )
        if self.selection_key not in _ENSEMBLE_SELECTION_KEYS:
            raise ConfigError(
                "ensemble.selection_key must be one of "
                f"{sorted(_ENSEMBLE_SELECTION_KEYS)}, got {self.selection_key!r}"
            )


@dataclass(frozen=True, slots=True)
class ParallelWorkflowConfig:
    """Explicit acyclic named dependencies; every declared input is required."""

    inputs: Mapping[str, Mapping[str, str]]
    max_parallel_roles: int = 1

    def __post_init__(self) -> None:
        _require_positive_int(self.max_parallel_roles, "parallel.max_parallel_roles")
        if not isinstance(self.inputs, Mapping) or not self.inputs:
            raise ConfigError("parallel.inputs must map every step to its named input sources")
        copied = {}
        for step, values in self.inputs.items():
            _require_identifier(step, "parallel step")
            if not isinstance(values, Mapping):
                raise ConfigError("parallel named inputs must be a mapping")
            row = {}
            for name, source in values.items():
                _require_identifier(name, "parallel input name")
                if name == "_omitted_producers":
                    raise ConfigError(
                        "parallel input name '_omitted_producers' is reserved for truncated joins"
                    )
                _require_identifier(source, "parallel input source")
                row[name] = source
            copied[step] = MappingProxyType(dict(sorted(row.items())))
        object.__setattr__(self, "inputs", MappingProxyType(copied))


def _validate_workflow_steps_and_roles(
    roles: Mapping[str, RoleConfig],
    steps: Mapping[str, StepConfig],
    step_list: tuple[StepConfig, ...],
) -> None:
    """Validate step-to-role references, candidate_from targets, and role kind invariants."""

    for step in step_list:
        if step.role not in roles:
            raise ConfigError(f"step {step.id!r} references unknown role {step.role!r}")
        role = roles[step.role]
        if role.prompt_ref is not None and step.input_template is not None:
            raise ConfigError(
                f"step {step.id!r}.input_template cannot override prompt_ref "
                f"{role.prompt_ref!r} owned by role {role.id!r}"
            )
        if step.candidate_from is not None:
            source = steps.get(step.candidate_from)
            if source is None:
                raise ConfigError(
                    f"step {step.id!r}.candidate_from references unknown step "
                    f"{step.candidate_from!r}"
                )
            if source.kind != "agent":
                raise ConfigError(f"step {step.id!r}.candidate_from must reference an agent step")

    role_kinds: dict[str, set[str]] = {role_id: set() for role_id in roles}
    for step in step_list:
        role_kinds[step.role].add(step.kind)
    unused_roles = sorted(role_id for role_id, kinds in role_kinds.items() if not kinds)
    if unused_roles:
        raise ConfigError(f"workflow contains unused roles: {unused_roles}")
    for role_id, kinds in role_kinds.items():
        if len(kinds) != 1:
            raise ConfigError(f"role {role_id!r} cannot be shared by agent and verifier steps")
        role = roles[role_id]
        kind = next(iter(kinds))
        if kind == "agent":
            if role.system_prompt is None:
                raise ConfigError(f"agent role {role_id!r}.system_prompt is required")
            if role.output_format is not None:
                raise ConfigError(
                    f"agent role {role_id!r}.output_format has no agent-step consumer"
                )
        if (
            kind == "verifier"
            and role.output_format is not None
            and role.output_format not in _AGENT_VERIFIER_OUTPUT_FORMATS
        ):
            raise ConfigError(
                f"verifier role {role_id!r}.output_format must be one of "
                f"{sorted(_AGENT_VERIFIER_OUTPUT_FORMATS)}, got {role.output_format!r}"
            )


@dataclass(frozen=True, slots=True)
class WorkflowConfig:
    """A complete immutable Workflow topology."""

    version: int
    name: str
    roles: tuple[RoleConfig, ...]
    steps: tuple[StepConfig, ...]
    entry_step: str | None
    transitions: tuple[TransitionConfig, ...] = ()
    ensemble: EnsembleConfig | None = None
    parallel: ParallelWorkflowConfig | None = None

    def __post_init__(self) -> None:
        if self.version != CONFIG_VERSION:
            raise ConfigError(
                f"unsupported workflow config version {self.version!r}; expected {CONFIG_VERSION}"
            )
        _require_identifier(self.name, "workflow.name")
        object.__setattr__(self, "roles", _typed_tuple(self.roles, RoleConfig, "roles"))
        object.__setattr__(self, "steps", _typed_tuple(self.steps, StepConfig, "steps"))
        object.__setattr__(
            self,
            "transitions",
            _typed_tuple(self.transitions, TransitionConfig, "transitions"),
        )
        if self.ensemble is not None and not isinstance(self.ensemble, EnsembleConfig):
            raise ConfigError("ensemble must be an EnsembleConfig")
        if not self.roles:
            raise ConfigError("workflow.roles must be non-empty")
        if not self.steps:
            raise ConfigError("workflow.steps must be non-empty")
        # A verifier judges a candidate, and the only producer of one is an agent
        # step: ``WorkflowInput`` carries the problem and nothing else, so with no
        # agent step ``_verification_request`` falls back to the problem statement
        # as the candidate and the run reports the problem back as its own answer.
        # Nothing downstream can read such a run either -- ``resource_summary``
        # names the solver runtime that a verifier-only topology never references.
        # Refuse the topology here, where the graph is first known, rather than
        # after the verifier calls have been paid for.
        if not any(step.kind == "agent" for step in self.steps):
            raise ConfigError(
                "workflow must declare at least one agent step; a verifier-only "
                "topology has no step that produces the candidate its verifiers judge"
            )

        roles = _unique_by_id(self.roles, "role")
        steps = _unique_by_id(self.steps, "step")
        if self.parallel is None:
            _require_identifier(self.entry_step, "workflow.entry_step")
            if self.entry_step not in steps:
                raise ConfigError(f"entry_step references unknown step {self.entry_step!r}")
            for owner in (*self.roles, *self.steps):
                template = owner.input_template
                if template is not None and _template_uses_inputs(template):
                    raise ConfigError(
                        f"{type(owner).__name__.removesuffix('Config').lower()} {owner.id!r}"
                        ".input_template uses {inputs}, which only parallel workflows"
                        " render; add workflow.parallel or remove the placeholder"
                    )
        elif not isinstance(self.parallel, ParallelWorkflowConfig):
            raise ConfigError("parallel must be ParallelWorkflowConfig")

        _validate_workflow_steps_and_roles(roles, steps, self.steps)

        outputs = [step for step in self.steps if step.output]
        if len(outputs) != 1:
            raise ConfigError(
                f"workflow must declare exactly one output step, found {len(outputs)}"
            )
        output_step = outputs[0]
        if self.parallel is not None:
            from alphaapollo.workflows.graph import validate_parallel_graph

            if self.entry_step is not None or self.transitions or self.ensemble is not None:
                raise ConfigError("parallel DAG cannot declare entry_step, transitions or ensemble")
            validate_parallel_graph(steps, roles, self.parallel.inputs, output_step.id, ConfigError)
            return
        semantic_route_validator = _facade_override(
            "_validate_semantic_route_reachability",
            _validate_semantic_route_reachability,
        )
        validate_workflow_graph(
            entry_step=self.entry_step,
            steps=steps,
            transitions=self.transitions,
            output_step_id=output_step.id,
            error_type=ConfigError,
            semantic_route_validator=semantic_route_validator,
        )
