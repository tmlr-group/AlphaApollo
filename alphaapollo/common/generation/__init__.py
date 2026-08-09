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

"""Backend-neutral generation contracts and API transports."""

from alphaapollo.common.generation.api import (
    GenerationError,
    OpenAICompatibleBackend,
)
from alphaapollo.common.generation.capture import (
    CaptureCompletenessError,
    CaptureError,
    InferenceCaptureInput,
    InferenceRecorder,
    RolloutAlignmentError,
    RolloutExecutionError,
    StoredInferenceCapture,
    UnsafeCaptureValue,
)
from alphaapollo.common.generation.fleet import (
    ModelEndpoint,
    ModelRegistry,
    load_registry,
)
from alphaapollo.common.generation.protocol import GenerationBackend
from alphaapollo.common.generation.routing import FleetBackend
from alphaapollo.common.generation.types import (
    GenerationCandidate,
    GenerationRequest,
    GenerationResponse,
    RequestContext,
    SamplingOptions,
    ToolCallRequest,
)

__all__ = [
    "CaptureCompletenessError",
    "CaptureError",
    "FleetBackend",
    "GenerationBackend",
    "GenerationCandidate",
    "GenerationError",
    "GenerationRequest",
    "GenerationResponse",
    "InferenceCaptureInput",
    "InferenceRecorder",
    "ModelEndpoint",
    "ModelRegistry",
    "OpenAICompatibleBackend",
    "RequestContext",
    "RolloutAlignmentError",
    "RolloutExecutionError",
    "SamplingOptions",
    "StoredInferenceCapture",
    "ToolCallRequest",
    "UnsafeCaptureValue",
    "load_registry",
]
