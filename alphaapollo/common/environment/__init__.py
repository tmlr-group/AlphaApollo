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
from alphaapollo.common.environment.config import (
    EnvironmentConfig,
    EnvironmentConfigError,
    EnvironmentToolConfig,
    SandboxSelection,
    load_environment_config,
)
from alphaapollo.common.environment.events import (
    EnvironmentCapture,
    EnvironmentCaptureKind,
    EnvironmentEventKind,
    EnvironmentEventSink,
    NullEnvironmentEventSink,
    RecordedEnvironmentEvent,
    RecordingEnvironmentEventSink,
    SensitiveEnvironmentInputError,
    TrajectoryCaptureReader,
    TrajectoryCaptureStore,
    TrajectoryEnvironmentEventSink,
    ensure_safe_environment_input,
    sanitize_capture_value,
)
from alphaapollo.common.environment.factory import (
    EnvironmentComponentRegistry,
    EnvironmentFactory,
    RoutingToolExecutor,
    ToolExecutorFactory,
    ToolRegistration,
)
from alphaapollo.common.environment.identifiers import (
    EnvironmentRunKey,
    make_environment_run_id,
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
    ToolAcquisitionError,
    ToolBridge,
    ToolBridgeResult,
    ToolExecutionError,
)
from alphaapollo.common.environment.trajectory import (
    EnvironmentCaptureRecord,
    EnvironmentReplayStep,
    EnvironmentTrajectoryError,
    EnvironmentTrajectoryReader,
    EnvironmentTrajectoryView,
)
from alphaapollo.common.environment.workspace import WorkspaceLease, WorkspaceProvider

__all__ = [
    "ActType",
    "AgentEnvironment",
    "CanonicalToolBridge",
    "Cleanup",
    "Env",
    "EnvironmentCapture",
    "EnvironmentCaptureKind",
    "EnvironmentCaptureRecord",
    "EnvironmentComponentRegistry",
    "EnvironmentConfig",
    "EnvironmentConfigError",
    "EnvironmentEventKind",
    "EnvironmentEventSink",
    "EnvironmentFactory",
    "EnvironmentLifecycleError",
    "EnvironmentObservation",
    "EnvironmentReplayStep",
    "EnvironmentRunKey",
    "EnvironmentSession",
    "EnvironmentState",
    "EnvironmentTrajectoryError",
    "EnvironmentTrajectoryReader",
    "EnvironmentTrajectoryView",
    "EnvironmentToolConfig",
    "EnvStepOutput",
    "FakeToolBridge",
    "NullEnvironmentEventSink",
    "ObsType",
    "RecordedEnvironmentEvent",
    "RecordingEnvironmentEventSink",
    "RoutingToolExecutor",
    "SandboxSelection",
    "SensitiveEnvironmentInputError",
    "ToolBridge",
    "ToolBridgeResult",
    "ToolAcquisitionError",
    "ToolExecutionError",
    "ToolExecutorFactory",
    "ToolRegistration",
    "TrajectoryCaptureReader",
    "TrajectoryCaptureStore",
    "TrajectoryEnvironmentEventSink",
    "WorkspaceLease",
    "WorkspaceProvider",
    "ensure_safe_environment_input",
    "load_environment_config",
    "make_environment_run_id",
    "sanitize_capture_value",
]
