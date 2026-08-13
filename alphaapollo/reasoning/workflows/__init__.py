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

"""Legacy evaluation/interactive Workflow implementation (issue #154).

New applications use :mod:`alphaapollo.workflows`. This package remains only
for durable eval/report/UI semantics that have not yet migrated.

``Problem -> Solver -> Verifier -> Revise -> Final Result``, driven by a versioned
``WorkflowConfig`` and run in no-tool or Python feedback conditions by config alone.
This package is a fresh, narrowed successor to the workflow-engine branch:
it drops the general DAG plan (a #154 non-goal) and keeps only the vanilla shape.
"""

from alphaapollo.reasoning.workflows.auto import (
    PlanTask,
    PlanValidation,
    run_auto_workflow,
    validate_plan,
)
from alphaapollo.reasoning.workflows.build import build_vanilla_workflow
from alphaapollo.reasoning.workflows.config import (
    CONFIG_VERSION,
    FEEDBACK_CONDITIONS,
    AgentSpec,
    EnsembleConfig,
    EvaluationConfig,
    Lean4Config,
    RetryPolicy,
    RoleConfig,
    ToolConfig,
    VerifierConfig,
    WorkflowConfig,
    WorkflowConfigError,
    WorkflowSpec,
    config_digest,
    feedback_mode_for_condition,
    load_config,
    parse_config,
)
from alphaapollo.reasoning.workflows.ensemble import (
    WorkflowOutcome,
    majority_vote,
    run_ensemble_workflow,
)
from alphaapollo.reasoning.workflows.fakes import FakeToolExecutor, ScriptedBackend
from alphaapollo.reasoning.workflows.graph import (
    AgentNode,
    GraphOutcome,
    GraphValidation,
    nodes_from_specs,
    run_agent_graph,
    validate_graph,
)
from alphaapollo.reasoning.workflows.result import WorkflowResult
from alphaapollo.reasoning.workflows.vanilla import VanillaWorkflow, parse_verdict

__all__ = [
    "CONFIG_VERSION",
    "AgentNode",
    "AgentSpec",
    "EnsembleConfig",
    "EvaluationConfig",
    "FEEDBACK_CONDITIONS",
    "FakeToolExecutor",
    "GraphOutcome",
    "GraphValidation",
    "Lean4Config",
    "PlanTask",
    "PlanValidation",
    "RoleConfig",
    "RetryPolicy",
    "ScriptedBackend",
    "ToolConfig",
    "VanillaWorkflow",
    "VerifierConfig",
    "WorkflowConfig",
    "WorkflowConfigError",
    "WorkflowOutcome",
    "WorkflowResult",
    "WorkflowSpec",
    "build_vanilla_workflow",
    "config_digest",
    "feedback_mode_for_condition",
    "load_config",
    "majority_vote",
    "nodes_from_specs",
    "parse_config",
    "parse_verdict",
    "run_ensemble_workflow",
    "run_agent_graph",
    "run_auto_workflow",
    "validate_graph",
    "validate_plan",
]
