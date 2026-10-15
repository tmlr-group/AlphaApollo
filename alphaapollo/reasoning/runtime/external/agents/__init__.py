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

"""Vendor protocol implementations of ``ExternalAgentSession``.

Print-mode sessions share the one-shot runner in ``external.cli``. The separate
``codex_app_server`` session owns its bidirectional process and persistent
conversation. Shared ``runtime.environment_episode`` owns continuation policy
and uses ``runtime.observation_history`` for public feedback files;
``_codex_observations`` is only an import compatibility alias. Trajectory
projection, episode state creation and workspace cleanup belong to ExternalAgentRuntime.
"""

from alphaapollo.reasoning.runtime.external.agents.claude_code import ClaudeCodeSession
from alphaapollo.reasoning.runtime.external.agents.codex import CodexSession
from alphaapollo.reasoning.runtime.external.agents.codex_app_server import CodexAppServerSession
from alphaapollo.reasoning.runtime.external.agents.fake import FakeExternalSession
from alphaapollo.reasoning.runtime.external.agents.pi import CodexViaPiSession, PiSession

__all__ = [
    "ClaudeCodeSession",
    "CodexSession",
    "CodexAppServerSession",
    "CodexViaPiSession",
    "FakeExternalSession",
    "PiSession",
]
