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

"""The closed registry the composition root selects an external agent through."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from alphaapollo.reasoning.runtime.external.agents import (
    ClaudeCodeSession,
    CodexSession,
    CodexViaPiSession,
    FakeExternalSession,
    PiSession,
)
from alphaapollo.reasoning.runtime.external.bridge import (
    alphaapollo_bridge,
    normalize_mcp_servers,
)
from alphaapollo.reasoning.runtime.external.cli import CliRunner
from alphaapollo.reasoning.runtime.external_agent_runtime import ExternalAgentSession

__all__ = [
    "ClaudeCodeSession",
    "CodexSession",
    "CodexViaPiSession",
    "FakeExternalSession",
    "PiSession",
    "alphaapollo_bridge",
    "available_agents",
    "normalize_mcp_servers",
    "session_factory",
]

_AGENTS: dict[str, type[Any]] = {
    "claude_code": ClaudeCodeSession,
    "codex": CodexSession,
    "codex_via_pi": CodexViaPiSession,
    "pi": PiSession,
    "fake": FakeExternalSession,
}

# Only these sessions drive a CLI and therefore have somewhere to apply a
# launcher-selected runner. The scripted fake is deliberately kept outside this
# capability instead of accepting configuration that it cannot honour.
_CLI_AGENTS = frozenset(_AGENTS) - {"fake"}


def available_agents() -> tuple[str, ...]:
    """Names accepted by :func:`session_factory`, in registration order."""

    return tuple(_AGENTS)


def session_factory(
    agent: str,
    options: Mapping[str, Any] | None = None,
    *,
    runner: CliRunner | None = None,
) -> Callable[[], ExternalAgentSession]:
    """Return a zero-argument factory building one fresh session per task.

    The registry is closed: an unknown name fails here rather than at the first
    subprocess call, so a typo in a run configuration is a configuration error.
    ``runner`` is the composition-owned execution seam for CLI-backed agents;
    scripted sessions reject it instead of silently ignoring isolation.
    """

    if agent not in _AGENTS:
        raise ValueError(f"unknown external agent {agent!r}; available: {sorted(_AGENTS)}")
    if options is not None and not isinstance(options, Mapping):
        raise TypeError("options must be a mapping")
    session_type = _AGENTS[agent]
    keyword_options = dict(options or {})
    if runner is not None and not callable(runner):
        raise TypeError("runner must be callable when provided")
    if runner is not None and "runner" in keyword_options:
        raise ValueError(
            "runner cannot be configured in both session options and the external launcher"
        )
    if agent not in _CLI_AGENTS and (runner is not None or "runner" in keyword_options):
        raise ValueError(f"external agent {agent!r} does not run a CLI and cannot use a runner")
    if runner is not None:
        keyword_options["runner"] = runner

    def create() -> ExternalAgentSession:
        return session_type(**keyword_options)

    return create
