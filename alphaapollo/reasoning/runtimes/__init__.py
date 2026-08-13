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

"""Legacy tool/evaluation runtime retained pending the #186 migration.

New applications use the singular :mod:`alphaapollo.reasoning.runtime` package.
"""

from alphaapollo.reasoning.runtimes.agent_runtime import (
    ENV_CONTRACT,
    AgentResult,
    AgentRuntime,
    AgentTask,
    AgentTurn,
    TokenUsage,
    ToolExchange,
)
from alphaapollo.reasoning.runtimes.alphaapollo_runtime import AlphaApolloAgentRuntime
from alphaapollo.reasoning.runtimes.environments import (
    PythonToolEnvironment,
    TextEnvironment,
    format_tool_response,
)

__all__ = [
    "ENV_CONTRACT",
    "AgentResult",
    "AgentRuntime",
    "AgentTask",
    "AgentTurn",
    "AlphaApolloAgentRuntime",
    "PythonToolEnvironment",
    "TextEnvironment",
    "TokenUsage",
    "ToolExchange",
    "format_tool_response",
]
