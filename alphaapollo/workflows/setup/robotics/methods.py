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

"""Validate and bind Robotics evaluation methods to shared execution resources.

Implementations live in ``alphaapollo.workflows.setup.robotics._methods``; this
module is the supported import surface for callers and tests.
"""

from __future__ import annotations

from alphaapollo.tool_execution.tools.episode_workspace import (
    interface_sha256 as workspace_interface_sha256,
)
from alphaapollo.tool_execution.tools.pi_file_tools import PiFileTools as PiFileTools
from alphaapollo.workflows.setup import runtime as runtime_resources
from alphaapollo.workflows.setup.robotics._methods.builder import (
    _build_evaluation_method as _build_evaluation_method,
)
from alphaapollo.workflows.setup.robotics._methods.builder import (
    _build_robotics_workflow_method as _build_robotics_workflow_method,
)
from alphaapollo.workflows.setup.robotics._methods.builder import (
    _probe_agent_runtime as _probe_agent_runtime,
)
from alphaapollo.workflows.setup.robotics._methods.builder import (
    _unwrap_robot_environment as _unwrap_robot_environment,
)
from alphaapollo.workflows.setup.robotics._methods.builder import (
    _with_conversation_header as _with_conversation_header,
)
from alphaapollo.workflows.setup.robotics._methods.capabilities import (
    _resolve_agent_capabilities as _resolve_agent_capabilities,
)
from alphaapollo.workflows.setup.robotics._methods.capabilities import (
    _resolve_toolset_capabilities as _resolve_toolset_capabilities,
)
from alphaapollo.workflows.setup.robotics._methods.fixtures import (
    _build_fake_evaluation_method as _build_fake_evaluation_method,
)
from alphaapollo.workflows.setup.robotics._methods.fixtures import (
    _build_replay_evaluation_method as _build_replay_evaluation_method,
)
from alphaapollo.workflows.setup.robotics._methods.fixtures import (
    _fake_evaluation_method_spec as _fake_evaluation_method_spec,
)
from alphaapollo.workflows.setup.robotics._methods.fixtures import (
    _FakeEvaluationMethod as _FakeEvaluationMethod,
)
from alphaapollo.workflows.setup.robotics._methods.fixtures import (
    _replay_method_spec as _replay_method_spec,
)
from alphaapollo.workflows.setup.robotics._methods.identity import (
    _agent_method_identity as _agent_method_identity,
)
from alphaapollo.workflows.setup.robotics._methods.identity import (
    _grounded_grasp_identity as _grounded_grasp_identity,
)
from alphaapollo.workflows.setup.robotics._methods.identity import (
    _robotics_memory_identity as _robotics_memory_identity,
)
from alphaapollo.workflows.setup.robotics._methods.identity import (
    _vla_service_identity as _vla_service_identity,
)
from alphaapollo.workflows.setup.robotics._methods.policies import (
    _agent_limits as _agent_limits,
)
from alphaapollo.workflows.setup.robotics._methods.policies import (
    _idle_fallback as _idle_fallback,
)
from alphaapollo.workflows.setup.robotics._methods.policies import (
    _min_vla_actions as _min_vla_actions,
)
from alphaapollo.workflows.setup.robotics._methods.policies import (
    _resolve_review_policy as _resolve_review_policy,
)
from alphaapollo.workflows.setup.robotics._methods.policies import (
    _vla_stall_policy as _vla_stall_policy,
)
from alphaapollo.workflows.setup.robotics._methods.specs import (
    _MAX_IDLE_MIN_STEPS as _MAX_IDLE_MIN_STEPS,
)
from alphaapollo.workflows.setup.robotics._methods.specs import (
    _MAX_IDLE_TURNS as _MAX_IDLE_TURNS,
)
from alphaapollo.workflows.setup.robotics._methods.specs import (
    _MAX_STALL_MOTION_M as _MAX_STALL_MOTION_M,
)
from alphaapollo.workflows.setup.robotics._methods.specs import (
    _MAX_STALL_WINDOW as _MAX_STALL_WINDOW,
)
from alphaapollo.workflows.setup.robotics._methods.specs import (
    _PI_CONFIGURED_DEFAULT_LABEL as _PI_CONFIGURED_DEFAULT_LABEL,
)
from alphaapollo.workflows.setup.robotics._methods.specs import (
    _PI_CONFIGURED_DEFAULT_TOOLS as _PI_CONFIGURED_DEFAULT_TOOLS,
)
from alphaapollo.workflows.setup.robotics._methods.specs import (
    _AgentCapabilities as _AgentCapabilities,
)
from alphaapollo.workflows.setup.robotics._methods.specs import (
    _AgentMethodSpec as _AgentMethodSpec,
)
from alphaapollo.workflows.setup.robotics._methods.specs import (
    _checks_locate_service as _checks_locate_service,
)
from alphaapollo.workflows.setup.robotics._methods.specs import (
    _robotics_workflow_digest as _robotics_workflow_digest,
)
from alphaapollo.workflows.setup.robotics._methods.specs import (
    _shared_vla_deployment as _shared_vla_deployment,
)
from alphaapollo.workflows.setup.robotics._methods.specs import (
    _single_agent_workflow as _single_agent_workflow,
)
from alphaapollo.workflows.setup.robotics._methods.specs import (
    _WorkflowMethodSpec as _WorkflowMethodSpec,
)
from alphaapollo.workflows.setup.robotics._methods.validation import (
    _validate_agent_method_options as _validate_agent_method_options,
)
from alphaapollo.workflows.setup.robotics._methods.validation import (
    _validate_robotics_workflow_options as _validate_robotics_workflow_options,
)
from alphaapollo.workflows.setup.robotics._methods.workspace import (
    WORKSPACE_MEMORY_AIDS as WORKSPACE_MEMORY_AIDS,
)
from alphaapollo.workflows.setup.robotics._methods.workspace import (
    WORKSPACE_SKILLS_MODES as WORKSPACE_SKILLS_MODES,
)
from alphaapollo.workflows.setup.robotics._methods.workspace import (
    WORKSPACE_SKILLS_REQUIRE as WORKSPACE_SKILLS_REQUIRE,
)
from alphaapollo.workflows.setup.robotics._methods.workspace import (
    _robot_cli_options as _robot_cli_options,
)
from alphaapollo.workflows.setup.robotics._methods.workspace import (
    _shell_options as _shell_options,
)
from alphaapollo.workflows.setup.robotics._methods.workspace import (
    _toolset_skills as _toolset_skills,
)
from alphaapollo.workflows.setup.robotics._methods.workspace import (
    _workspace_options as _workspace_options,
)
from alphaapollo.workflows.setup.robotics._methods.workspace import (
    _workspace_skills as _workspace_skills,
)
from alphaapollo.workflows.setup.robotics._methods.workspace import (
    workspace_pi_tools as workspace_pi_tools,
)
from alphaapollo.workflows.setup.robotics._methods.workspace import (
    workspace_shell_tools as workspace_shell_tools,
)

__all__ = [
    "PiFileTools",
    "WORKSPACE_MEMORY_AIDS",
    "WORKSPACE_SKILLS_MODES",
    "WORKSPACE_SKILLS_REQUIRE",
    "_AgentCapabilities",
    "_AgentMethodSpec",
    "_FakeEvaluationMethod",
    "_MAX_IDLE_MIN_STEPS",
    "_MAX_IDLE_TURNS",
    "_MAX_STALL_MOTION_M",
    "_MAX_STALL_WINDOW",
    "_PI_CONFIGURED_DEFAULT_LABEL",
    "_PI_CONFIGURED_DEFAULT_TOOLS",
    "_WorkflowMethodSpec",
    "_agent_limits",
    "_agent_method_identity",
    "_build_evaluation_method",
    "_build_fake_evaluation_method",
    "_build_replay_evaluation_method",
    "_build_robotics_workflow_method",
    "_checks_locate_service",
    "_fake_evaluation_method_spec",
    "_grounded_grasp_identity",
    "_idle_fallback",
    "_min_vla_actions",
    "_probe_agent_runtime",
    "_replay_method_spec",
    "_resolve_agent_capabilities",
    "_resolve_review_policy",
    "_resolve_toolset_capabilities",
    "_robot_cli_options",
    "_robotics_memory_identity",
    "_robotics_workflow_digest",
    "_shared_vla_deployment",
    "_shell_options",
    "_single_agent_workflow",
    "_toolset_skills",
    "_unwrap_robot_environment",
    "_validate_agent_method_options",
    "_validate_robotics_workflow_options",
    "_vla_service_identity",
    "_vla_stall_policy",
    "_with_conversation_header",
    "_workspace_options",
    "_workspace_skills",
    "runtime_resources",
    "workspace_interface_sha256",
    "workspace_pi_tools",
    "workspace_shell_tools",
]
