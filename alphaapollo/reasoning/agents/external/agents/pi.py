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

"""pi (earendil-works/pi) as an external agent session.

Implementations are split by responsibility under ``external.agents._pi``; this
module is the supported public import surface for callers and tests.
"""

from __future__ import annotations

from alphaapollo.reasoning.agents.external.agents._pi.config import (
    _CONTEXT_BUDGET_PREFIX as _CONTEXT_BUDGET_PREFIX,
)
from alphaapollo.reasoning.agents.external.agents._pi.config import (
    AUDIT_ENV,
    CONTEXT_ENV,
    CONVERSATION_HEADER,
    CONVERSATION_ID_ENV,
    EXTENSION_PATH,
    IMAGE_HISTORY_ENV,
    IMAGE_HISTORY_SLACK_ENV,
    INITIAL_CONTENT_ENV,
    MODEL_CALLS_ENV,
    RUN_ID_ENV,
    SAMPLING_ENV,
    SERVERS_ENV,
    TOKENIZE_TIMEOUT_ENV,
    PiContextExhausted,
)
from alphaapollo.reasoning.agents.external.agents._pi.config import (
    CONTINUE_LIMIT_ENV as CONTINUE_LIMIT_ENV,
)
from alphaapollo.reasoning.agents.external.agents._pi.config import (
    EXACT_SYSTEM_ENV as EXACT_SYSTEM_ENV,
)
from alphaapollo.reasoning.agents.external.agents._pi.config import (
    PI_DEFAULT_COMPACTION as PI_DEFAULT_COMPACTION,
)
from alphaapollo.reasoning.agents.external.agents._pi.config import (
    _request_options_failure as _request_options_failure,
)
from alphaapollo.reasoning.agents.external.agents._pi.config import (
    pi_compaction_settings as pi_compaction_settings,
)
from alphaapollo.reasoning.agents.external.agents._pi.events import (
    _tool_result_event as _tool_result_event,
)
from alphaapollo.reasoning.agents.external.agents._pi.observation import (
    _MAX_INITIAL_CONTENT_BYTES as _MAX_INITIAL_CONTENT_BYTES,
)
from alphaapollo.reasoning.agents.external.agents._pi.observation import (
    time as time,
)
from alphaapollo.reasoning.agents.external.agents._pi.probes import (
    PiConfiguredDefaultIdentity,
    probe_pi_cli_version,
    probe_pi_configured_default,
    probe_pi_model_api,
)
from alphaapollo.reasoning.agents.external.agents._pi.probes import (
    subprocess as subprocess,
)
from alphaapollo.reasoning.agents.external.agents._pi.session import (
    CodexViaPiSession,
    PiSession,
)
from alphaapollo.reasoning.agents.external.agents._pi.stream import (
    parse_mode_json,
)

__all__ = [
    "AUDIT_ENV",
    "CONTEXT_ENV",
    "CONVERSATION_HEADER",
    "CONVERSATION_ID_ENV",
    "EXTENSION_PATH",
    "IMAGE_HISTORY_ENV",
    "IMAGE_HISTORY_SLACK_ENV",
    "INITIAL_CONTENT_ENV",
    "MODEL_CALLS_ENV",
    "RUN_ID_ENV",
    "SAMPLING_ENV",
    "SERVERS_ENV",
    "TOKENIZE_TIMEOUT_ENV",
    "CodexViaPiSession",
    "PiConfiguredDefaultIdentity",
    "PiContextExhausted",
    "PiSession",
    "parse_mode_json",
    "probe_pi_cli_version",
    "probe_pi_configured_default",
    "probe_pi_model_api",
]
