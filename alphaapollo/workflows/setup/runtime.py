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

"""Validate and construct Runtimes, tool grants, and generation backends.

Implementations live in ``alphaapollo.workflows.setup._runtime``; this module is
the supported import surface for callers and tests.
"""

from __future__ import annotations

import time as time

from alphaapollo.workflows.setup._runtime.backends import (
    _build_backend as _build_backend,
)
from alphaapollo.workflows.setup._runtime.backends import (
    _canonical_openai_backend_type as _canonical_openai_backend_type,
)
from alphaapollo.workflows.setup._runtime.backends import (
    _validate_backend_options as _validate_backend_options,
)
from alphaapollo.workflows.setup._runtime.builder import (
    _bind_runtime_tools as _bind_runtime_tools,
)
from alphaapollo.workflows.setup._runtime.builder import (
    _build_external_runtime as _build_external_runtime,
)
from alphaapollo.workflows.setup._runtime.builder import (
    _build_runtime as _build_runtime,
)
from alphaapollo.workflows.setup._runtime.external_session import (
    _external_session_options as _external_session_options,
)
from alphaapollo.workflows.setup._runtime.external_session import (
    _math_bridge_environment as _math_bridge_environment,
)
from alphaapollo.workflows.setup._runtime.external_session import (
    _merge_bridge_environment as _merge_bridge_environment,
)
from alphaapollo.workflows.setup._runtime.external_session import (
    _probe_external_session as _probe_external_session,
)
from alphaapollo.workflows.setup._runtime.specs import (
    _MATH_TOOL_AGENTS as _MATH_TOOL_AGENTS,
)
from alphaapollo.workflows.setup._runtime.specs import (
    _configured_runtime_tools as _configured_runtime_tools,
)
from alphaapollo.workflows.setup._runtime.specs import (
    _effective_workflow_config as _effective_workflow_config,
)
from alphaapollo.workflows.setup._runtime.specs import (
    _expand_tool_ids as _expand_tool_ids,
)
from alphaapollo.workflows.setup._runtime.specs import (
    _external_agents as _external_agents,
)
from alphaapollo.workflows.setup._runtime.specs import (
    _needed_runtime_keys as _needed_runtime_keys,
)
from alphaapollo.workflows.setup._runtime.specs import (
    _ResolvedRuntime as _ResolvedRuntime,
)
from alphaapollo.workflows.setup._runtime.specs import (
    _runtime_tool_ids as _runtime_tool_ids,
)
from alphaapollo.workflows.setup._runtime.specs import (
    _uses_pi_configured_default as _uses_pi_configured_default,
)
from alphaapollo.workflows.setup._runtime.specs import (
    _validate_external_runtime_role_models as _validate_external_runtime_role_models,
)
from alphaapollo.workflows.setup._runtime.transport import (
    _RETRY_BASE_S as _RETRY_BASE_S,
)
from alphaapollo.workflows.setup._runtime.transport import (
    _RETRY_CAP_S as _RETRY_CAP_S,
)
from alphaapollo.workflows.setup._runtime.transport import (
    _TRANSIENT_STATUS_CODES as _TRANSIENT_STATUS_CODES,
)
from alphaapollo.workflows.setup._runtime.transport import (
    _FakeBackend as _FakeBackend,
)
from alphaapollo.workflows.setup._runtime.transport import (
    _FakeResponse as _FakeResponse,
)
from alphaapollo.workflows.setup._runtime.transport import (
    _generation_identity as _generation_identity,
)
from alphaapollo.workflows.setup._runtime.transport import (
    _is_transient_generation_error as _is_transient_generation_error,
)
from alphaapollo.workflows.setup._runtime.transport import (
    _last_message_content as _last_message_content,
)
from alphaapollo.workflows.setup._runtime.transport import (
    _message_content as _message_content,
)
from alphaapollo.workflows.setup._runtime.transport import (
    _OwnedGenerationBackend as _OwnedGenerationBackend,
)
from alphaapollo.workflows.setup._runtime.transport import (
    _remaining_clock_s as _remaining_clock_s,
)
from alphaapollo.workflows.setup._runtime.transport import (
    _validate_generation_requests as _validate_generation_requests,
)
from alphaapollo.workflows.setup._runtime.transport import (
    _validate_generation_response_identity as _validate_generation_response_identity,
)
from alphaapollo.workflows.setup._runtime.validation import (
    _validate_external_runtime_resource as _validate_external_runtime_resource,
)
from alphaapollo.workflows.setup._runtime.validation import (
    _validate_runtime_resource as _validate_runtime_resource,
)

__all__ = [
    "_FakeBackend",
    "_FakeResponse",
    "_MATH_TOOL_AGENTS",
    "_OwnedGenerationBackend",
    "_RETRY_BASE_S",
    "_RETRY_CAP_S",
    "_ResolvedRuntime",
    "_TRANSIENT_STATUS_CODES",
    "_bind_runtime_tools",
    "_build_backend",
    "_build_external_runtime",
    "_build_runtime",
    "_canonical_openai_backend_type",
    "_configured_runtime_tools",
    "_effective_workflow_config",
    "_expand_tool_ids",
    "_external_agents",
    "_external_session_options",
    "_generation_identity",
    "_is_transient_generation_error",
    "_last_message_content",
    "_math_bridge_environment",
    "_merge_bridge_environment",
    "_message_content",
    "_needed_runtime_keys",
    "_probe_external_session",
    "_remaining_clock_s",
    "_runtime_tool_ids",
    "_uses_pi_configured_default",
    "_validate_backend_options",
    "_validate_external_runtime_resource",
    "_validate_external_runtime_role_models",
    "_validate_generation_requests",
    "_validate_generation_response_identity",
    "_validate_runtime_resource",
    "time",
]
