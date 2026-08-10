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

from alphaapollo.common.environment.base import (
    ActType,
    BaseEnvironment,
    Env,
    EnvStepOutput,
    ObsType,
)
from alphaapollo.common.environment.default import Cleanup, DefaultEnvironment
from alphaapollo.common.environment.default.tool_bridge import (
    ExecutorToolBridge,
    FakeToolBridge,
    GatewayToolBridge,
    TextOnlyToolBridge,
    ToolBridge,
    ToolBridgeResult,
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
from alphaapollo.common.environment.registry import (
    available_environments,
    create_environment,
    get_environment_factory,
    register_environment,
)
from alphaapollo.common.environment.runtime_adapter import (
    EnvironmentRuntimeError,
    RuntimeEnvironmentAdapter,
)
from alphaapollo.common.environment.session import EnvironmentSession
from alphaapollo.common.environment.state import (
    EnvironmentLifecycleError,
    EnvironmentObservation,
    EnvironmentState,
)
from alphaapollo.common.environment.trajectory import (
    EnvironmentCaptureRecord,
    EnvironmentReplayStep,
    EnvironmentTrajectoryError,
    EnvironmentTrajectoryReader,
    EnvironmentTrajectoryView,
)
from alphaapollo.common.environment.types import (
    EnvironmentContext,
    EnvironmentInitResult,
    EnvironmentTransition,
)
from alphaapollo.common.environment.workspace import WorkspaceLease, WorkspaceProvider

__all__ = [
    "ActType",
    "BaseEnvironment",
    "DefaultEnvironment",
    "RuntimeEnvironmentAdapter",
    "Cleanup",
    "Env",
    "EnvironmentCapture",
    "EnvironmentCaptureKind",
    "EnvironmentCaptureRecord",
    "EnvironmentContext",
    "EnvironmentEventKind",
    "EnvironmentEventSink",
    "EnvironmentLifecycleError",
    "EnvironmentInitResult",
    "EnvironmentObservation",
    "EnvironmentReplayStep",
    "EnvironmentRuntimeError",
    "EnvironmentSession",
    "EnvironmentState",
    "EnvironmentTrajectoryError",
    "EnvironmentTrajectoryReader",
    "EnvironmentTrajectoryView",
    "EnvironmentTransition",
    "EnvStepOutput",
    "ExecutorToolBridge",
    "FakeToolBridge",
    "GatewayToolBridge",
    "NullEnvironmentEventSink",
    "ObsType",
    "RecordedEnvironmentEvent",
    "RecordingEnvironmentEventSink",
    "SensitiveEnvironmentInputError",
    "TextOnlyToolBridge",
    "ToolBridge",
    "ToolBridgeResult",
    "TrajectoryCaptureReader",
    "TrajectoryCaptureStore",
    "TrajectoryEnvironmentEventSink",
    "WorkspaceLease",
    "WorkspaceProvider",
    "available_environments",
    "create_environment",
    "ensure_safe_environment_input",
    "get_environment_factory",
    "register_environment",
    "sanitize_capture_value",
]
