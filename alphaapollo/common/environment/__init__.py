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

"""Backend-neutral environment lifecycle contracts and composition seams."""

from alphaapollo.common.environment.agent_environment import AgentEnvironment, Cleanup
from alphaapollo.common.environment.base import ActType, Env, EnvStepOutput, ObsType
from alphaapollo.common.environment.events import (
    EnvironmentEventKind,
    EnvironmentEventSink,
    NullEnvironmentEventSink,
    RecordedEnvironmentEvent,
    RecordingEnvironmentEventSink,
    TrajectoryEnvironmentEventSink,
)
from alphaapollo.common.environment.session import EnvironmentSession
from alphaapollo.common.environment.state import (
    EnvironmentLifecycleError,
    EnvironmentObservation,
    EnvironmentState,
)
from alphaapollo.common.environment.tool_bridge import (
    CanonicalToolBridge,
    FakeToolBridge,
    ToolBridge,
    ToolBridgeResult,
    ToolExecutionError,
)

__all__ = [
    "ActType",
    "AgentEnvironment",
    "CanonicalToolBridge",
    "Cleanup",
    "Env",
    "EnvironmentEventKind",
    "EnvironmentEventSink",
    "EnvironmentLifecycleError",
    "EnvironmentObservation",
    "EnvironmentSession",
    "EnvironmentState",
    "EnvStepOutput",
    "FakeToolBridge",
    "NullEnvironmentEventSink",
    "ObsType",
    "RecordedEnvironmentEvent",
    "RecordingEnvironmentEventSink",
    "ToolBridge",
    "ToolBridgeResult",
    "ToolExecutionError",
    "TrajectoryEnvironmentEventSink",
]
