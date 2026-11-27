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

"""AlphaApollo model-to-Environment trajectory runtime.

This module is the supported public import surface for the native
:class:`AlphaApolloAgentRuntime`, :class:`EnvironmentProjector`, and
:class:`NativeSchedulingOptions`. Implementations are split by responsibility
under the sibling private package ``_alphaapollo_agent_runtime``:

- ``contracts``: runtime protocols, immutable ``_EnvironmentTransition``, and
  boundary validation/normalization helpers.
- ``observations``: multimodal image-history windowing and OpenAI tool schema
  indexing and grant checks.
- ``generation``: generation request building, prompt group identity hashing,
  request/response validation, and termination/cancellation classification.
- ``environment_batch``: thread-affine ``_PerSlotEnvironmentBatch`` lifting and
  projector lookup.
- ``turns``: batch-round initialization, history/continuation prefixes, action
  projection, masked stepping, and transition recording.
- ``runtime``: ``AlphaApolloAgentRuntime`` configuration, batch/async dispatch,
  auxiliary generation, and independent rollout lifecycle.
"""

from __future__ import annotations

from alphaapollo.reasoning.agents._alphaapollo_agent_runtime.contracts import (
    EnvironmentProjector,
)
from alphaapollo.reasoning.agents._alphaapollo_agent_runtime.contracts import (
    _EnvironmentBatch as _EnvironmentBatch,
)
from alphaapollo.reasoning.agents._alphaapollo_agent_runtime.contracts import (
    _EnvironmentInit as _EnvironmentInit,
)
from alphaapollo.reasoning.agents._alphaapollo_agent_runtime.contracts import (
    _EnvironmentProjectionSource as _EnvironmentProjectionSource,
)
from alphaapollo.reasoning.agents._alphaapollo_agent_runtime.contracts import (
    _EnvironmentTransition as _EnvironmentTransition,
)
from alphaapollo.reasoning.agents._alphaapollo_agent_runtime.contracts import (
    _GenerationBatch as _GenerationBatch,
)
from alphaapollo.reasoning.agents._alphaapollo_agent_runtime.contracts import (
    _normalize_init as _normalize_init,
)
from alphaapollo.reasoning.agents._alphaapollo_agent_runtime.contracts import (
    _normalize_messages as _normalize_messages,
)
from alphaapollo.reasoning.agents._alphaapollo_agent_runtime.contracts import (
    _normalize_transition as _normalize_transition,
)
from alphaapollo.reasoning.agents._alphaapollo_agent_runtime.contracts import (
    _require_projector as _require_projector,
)
from alphaapollo.reasoning.agents._alphaapollo_agent_runtime.contracts import (
    _validate_tasks as _validate_tasks,
)
from alphaapollo.reasoning.agents._alphaapollo_agent_runtime.environment_batch import (
    _PerSlotEnvironmentBatch as _PerSlotEnvironmentBatch,
)
from alphaapollo.reasoning.agents._alphaapollo_agent_runtime.generation import (
    _align_transitions as _align_transitions,
)
from alphaapollo.reasoning.agents._alphaapollo_agent_runtime.generation import (
    _content_of as _content_of,
)
from alphaapollo.reasoning.agents._alphaapollo_agent_runtime.generation import (
    _generation_group_id as _generation_group_id,
)
from alphaapollo.reasoning.agents._alphaapollo_agent_runtime.generation import (
    _is_cancellation as _is_cancellation,
)
from alphaapollo.reasoning.agents._alphaapollo_agent_runtime.generation import (
    _terminate_slots_once as _terminate_slots_once,
)
from alphaapollo.reasoning.agents._alphaapollo_agent_runtime.generation import (
    _termination_reason as _termination_reason,
)
from alphaapollo.reasoning.agents._alphaapollo_agent_runtime.generation import (
    _validate_generation_requests as _validate_generation_requests,
)
from alphaapollo.reasoning.agents._alphaapollo_agent_runtime.generation import (
    _validate_generation_responses as _validate_generation_responses,
)
from alphaapollo.reasoning.agents._alphaapollo_agent_runtime.observations import (
    _OMITTED_IMAGES_TEXT as _OMITTED_IMAGES_TEXT,
)
from alphaapollo.reasoning.agents._alphaapollo_agent_runtime.observations import (
    _episode_schemas as _episode_schemas,
)
from alphaapollo.reasoning.agents._alphaapollo_agent_runtime.observations import (
    _index_tool_schemas as _index_tool_schemas,
)
from alphaapollo.reasoning.agents._alphaapollo_agent_runtime.observations import (
    _uses_episode_schemas as _uses_episode_schemas,
)
from alphaapollo.reasoning.agents._alphaapollo_agent_runtime.observations import (
    _window_image_history as _window_image_history,
)
from alphaapollo.reasoning.agents._alphaapollo_agent_runtime.runtime import (
    AlphaApolloAgentRuntime,
)
from alphaapollo.reasoning.agents.native_scheduling import NativeSchedulingOptions

__all__ = ["AlphaApolloAgentRuntime", "EnvironmentProjector", "NativeSchedulingOptions"]
