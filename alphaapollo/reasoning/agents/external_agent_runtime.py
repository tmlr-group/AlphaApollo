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

"""Run a third-party coding agent behind the shared :class:`AgentRuntime` contract.

This module is the supported public import surface for external agent runtime
contracts, trajectory projection, and execution. Implementations are split by
responsibility under the sibling private package ``_external_agent_runtime``:

- ``contracts``: constants, immutable event/outcome records, session protocol,
  and encoding helpers.
- ``validation``: constructor configuration and batch-entry validation.
- ``transitions``: turn splitting, synthesized observations, and Environment
  transition binding and aggregation.
- ``projection``: pure ``project_outcome`` trajectory reconstruction.
- ``workspace``: workflow workspace path identity, ephemeral workspace
  allocation, and candidate file snapshotting.
- ``cleanup``: deferred tool-socket, Environment-socket, and workspace cleanup
  coordination.
- ``session``: session invocation, initial observation prompt preparation, and
  post-termination grace stopping.
- ``execution``: per-task Environment/tool socket bridging, execution, and
  resource retirement.
- ``auxiliary``: auxiliary controller planning and local JSON/schema validation.
- ``runtime``: ``ExternalAgentRuntime`` batch orchestration and reused
  session/workspace lifecycle.
"""

from __future__ import annotations

from alphaapollo.reasoning.agents._external_agent_runtime.contracts import (
    ENVIRONMENT_MODES as ENVIRONMENT_MODES,
)
from alphaapollo.reasoning.agents._external_agent_runtime.contracts import (
    EVENT_KINDS,
    POLICY_SOURCE_EXTERNAL_AGENT,
    TERMINATION_REASONS,
    ExternalAgentSession,
    ExternalAuxiliaryError,
    ExternalEvent,
    ExternalRunOutcome,
    encode_arguments,
    flatten_content_blocks,
)
from alphaapollo.reasoning.agents._external_agent_runtime.contracts import (
    FINAL_RESPONSE_MODES as FINAL_RESPONSE_MODES,
)
from alphaapollo.reasoning.agents._external_agent_runtime.projection import (
    project_outcome,
)
from alphaapollo.reasoning.agents._external_agent_runtime.runtime import (
    ExternalAgentRuntime,
)
from alphaapollo.reasoning.agents._external_agent_runtime.session import (
    _external_initial_prompt as _external_initial_prompt,
)
from alphaapollo.reasoning.agents._external_agent_runtime.session import (
    _run_external_session as _run_external_session,
)
from alphaapollo.reasoning.agents._external_agent_runtime.transitions import (
    _aggregate_environment_transitions as _aggregate_environment_transitions,
)
from alphaapollo.reasoning.agents._external_agent_runtime.workspace import (
    workflow_workspace_path,
)

__all__ = [
    "EVENT_KINDS",
    "POLICY_SOURCE_EXTERNAL_AGENT",
    "TERMINATION_REASONS",
    "ExternalAgentRuntime",
    "ExternalAgentSession",
    "ExternalAuxiliaryError",
    "ExternalEvent",
    "ExternalRunOutcome",
    "encode_arguments",
    "flatten_content_blocks",
    "project_outcome",
    "workflow_workspace_path",
]
