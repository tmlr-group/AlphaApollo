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

"""VanillaWorkflow: the config-driven two-day vertical slice (issue #154).

``Problem -> Solver -> Verifier -> Revise -> Final Result``, driven by a versioned
``WorkflowConfig`` and run in ``no_tool`` / ``python_code`` conditions by config
alone. This package is a fresh, narrowed successor to the workflow-engine branch:
it drops the general DAG plan (a #154 non-goal) and keeps only the vanilla shape.
"""

from alphaapollo.reasoning.workflows.build import (
    RoleRuntime,
    build_role_runtime,
    build_vanilla_workflow,
)
from alphaapollo.reasoning.workflows.config import (
    CONFIG_VERSION,
    EvaluationConfig,
    RoleConfig,
    ToolConfig,
    WorkflowConfig,
    WorkflowConfigError,
    config_digest,
    load_config,
    parse_config,
)
from alphaapollo.reasoning.workflows.fakes import FakeToolExecutor, ScriptedBackend
from alphaapollo.reasoning.workflows.graph import (
    AgentNode,
    GraphOutcome,
    GraphValidation,
    run_agent_graph,
    validate_graph,
)
from alphaapollo.reasoning.workflows.plan_modes import (
    PlanModeOutcome,
    PlanTask,
    PlanValidation,
    majority_vote,
    run_consensus_workflow,
    run_dynamic_workflow,
    run_template_workflow,
    validate_plan,
)
from alphaapollo.reasoning.workflows.result import WorkflowResult
from alphaapollo.reasoning.workflows.vanilla import VanillaWorkflow, parse_verdict

__all__ = [
    "CONFIG_VERSION",
    "AgentNode",
    "EvaluationConfig",
    "FakeToolExecutor",
    "GraphOutcome",
    "GraphValidation",
    "PlanModeOutcome",
    "PlanTask",
    "PlanValidation",
    "RoleConfig",
    "RoleRuntime",
    "ScriptedBackend",
    "ToolConfig",
    "VanillaWorkflow",
    "WorkflowConfig",
    "WorkflowConfigError",
    "WorkflowResult",
    "build_role_runtime",
    "build_vanilla_workflow",
    "config_digest",
    "load_config",
    "majority_vote",
    "parse_config",
    "parse_verdict",
    "run_agent_graph",
    "run_consensus_workflow",
    "run_dynamic_workflow",
    "run_template_workflow",
    "validate_graph",
    "validate_plan",
]
