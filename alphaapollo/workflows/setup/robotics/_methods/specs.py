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

"""Shared Robotics method spec dataclasses, constants, and pure primitives."""

from __future__ import annotations

import hashlib
import json
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, TypeVar

from alphaapollo.workflows.config import (
    ConfigError,
    ResourceConfig,
    RoleConfig,
    StepConfig,
    WorkflowConfig,
)
from alphaapollo.workflows.plans import WorkflowPlan as Workflow
from alphaapollo.workflows.setup import runtime as runtime_resources

if TYPE_CHECKING:
    from alphaapollo.domains.robotics.planning.methods._agentic.idle_fallback import (
        IdleFallbackPolicy,
    )
    from alphaapollo.domains.robotics.tools.vla import VLAStallPolicy
    from alphaapollo.workflows.setup.robotics import providers
    from alphaapollo.workflows.setup.robotics.config import RoboticsRunConfig

_FACADE_MODULE_NAME = "alphaapollo.workflows.setup.robotics.methods"
_T = TypeVar("_T")

_PI_CONFIGURED_DEFAULT_LABEL = "pi-configured-default"
_PI_CONFIGURED_DEFAULT_TOOLS = ("vla_act", "finish")
# Bounds for the opt-in idle-Agent VLA handoff (driver.options.idle_fallback).
_MAX_IDLE_TURNS = 1000
_MAX_IDLE_MIN_STEPS = 1000
# Bounds for the opt-in vla_act no-motion stop (driver.options.vla_stall_policy).
_MAX_STALL_WINDOW = 50
_MAX_STALL_MOTION_M = 1.0


def _facade_override(name: str, default: _T) -> _T:
    """Resolve an attribute via the facade module when loaded so test overrides apply."""

    facade = sys.modules.get(_FACADE_MODULE_NAME)
    return getattr(facade, name, default) if facade is not None else default


def _require_bool(value: object, where: str) -> bool:
    if type(value) is not bool:
        raise ConfigError(f"{where} must be a boolean")
    return value


def _mapping_enabled(mapping: object, key: str) -> bool:
    if not isinstance(mapping, Mapping):
        return False
    entry = mapping.get(key)
    return isinstance(entry, Mapping) and entry.get("enabled") is True


def _robotics_workflow_digest(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _checks_locate_service(toolset: str | None) -> bool:
    """Whether a run checks its single-view locate service (/health, identity, faults).

    The v1 family does; v0 single view calls its service as on earlier methods.
    """

    from alphaapollo.domains.robotics.tools import default_toolset

    return toolset in default_toolset.V1_FAMILY_TOOLSET_IDS


def _shared_vla_deployment(config: RoboticsRunConfig) -> Mapping[str, Any] | None:
    """The options of an operator-owned shared RoboDojo policy service, if one is used."""

    deployment = config.deployment
    if (
        deployment is None
        or deployment.type != "robodojo_native"
        or deployment.options.get("lifecycle") != "external"
    ):
        return None
    return deployment.options


def _is_vla_direct_routing(spec: _AgentMethodSpec | None) -> bool:
    return (
        spec is not None
        and spec.physical_form_routing is not None
        and spec.physical_form_routing.mode == "vla_direct"
    )


@dataclass(frozen=True, slots=True)
class _AgentCapabilities:
    """Robot tool bindings shared by single-Agent and Workflow execution."""

    tool_ids: tuple[str, ...]
    perception: providers._PerceptionSpec | None
    arm_names: tuple[str, ...]
    # Episode-workspace tools; granted to the runtime, served by the workspace.
    workspace_tool_ids: tuple[str, ...] = ()

    @property
    def runtime_tool_ids(self) -> tuple[str, ...]:
        return (*self.tool_ids, *self.workspace_tool_ids)


@dataclass(frozen=True, slots=True)
class _AgentMethodSpec:
    runtime_spec: runtime_resources._ResolvedRuntime
    system_prompt: str
    max_vla_actions: int
    tool_timeout_s: int | float | None
    capabilities: _AgentCapabilities
    pi_configured_default: bool
    vla_review: bool
    require_original_vla_instruction: bool
    vla_action_receipts: bool
    public_time_budget: bool
    # None preserves the omitted identity field; the runner uses upright.
    image_frame: str | None
    min_vla_actions: int | None = None
    idle_fallback: IdleFallbackPolicy | None = None
    vla_stall_policy: VLAStallPolicy | None = None
    workspace: Mapping[str, Any] | None = None
    action_feedback: bool = False
    prompt_layers: Mapping[str, Any] | None = None
    task_requirements: Mapping[str, tuple[str, ...]] | None = None
    toolset: str | None = None
    # (name, one-line description) of the skills a v1 toolset lists in its prompt.
    toolset_skills: tuple[tuple[str, str], ...] | None = None
    locate_service: str | None = None
    model_image_format: str | None = None
    workflow_control: Any | None = None
    physical_form_routing: Any | None = None

    @property
    def runtime(self) -> ResourceConfig:
        return self.runtime_spec.resource

    @property
    def runtime_max_turns(self) -> int | None:
        return None if self.runtime.type == "external" else self.runtime_spec.options["max_turns"]


@dataclass(frozen=True, slots=True)
class _WorkflowMethodSpec:
    workflow: Workflow
    runtimes: Mapping[str, runtime_resources._ResolvedRuntime]
    runtime_tools: Mapping[str, tuple[str, ...]]
    max_turns: int | None
    max_vla_actions: int
    tool_timeout_s: int | float | None
    capabilities: _AgentCapabilities
    single_agent: _AgentMethodSpec | None = None
    prompt_layers: Mapping[str, Any] | None = None


def _single_agent_workflow(
    config: RoboticsRunConfig, spec: _AgentMethodSpec
) -> _WorkflowMethodSpec:
    """Normalize the supported Agent recipe into the shared one-node graph."""

    assert config.driver is not None
    runtime_name = config.driver.options["runtime"]
    workflow = Workflow.from_config(
        WorkflowConfig(
            version=1,
            name="robotics_agent",
            roles=(
                RoleConfig(
                    id="agent",
                    target=runtime_name,
                    system_prompt=spec.system_prompt.strip(),
                    tools=spec.capabilities.runtime_tool_ids,
                    input_template="{problem}",
                ),
            ),
            steps=(StepConfig(id="agent", kind="agent", role="agent", output=True),),
            entry_step="agent",
        )
    )
    return _WorkflowMethodSpec(
        workflow=workflow,
        runtimes={runtime_name: spec.runtime_spec},
        runtime_tools={runtime_name: spec.capabilities.runtime_tool_ids},
        max_turns=spec.runtime_max_turns,
        max_vla_actions=spec.max_vla_actions,
        tool_timeout_s=spec.tool_timeout_s,
        capabilities=spec.capabilities,
        single_agent=spec,
        prompt_layers=spec.prompt_layers,
    )
