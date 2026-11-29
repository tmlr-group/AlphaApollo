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

"""Preflight Pi CLI version and RPC state probes without model requests."""

from __future__ import annotations

import json
import subprocess
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from alphaapollo.reasoning.agents.external.agents._pi.config import (
    _PREFLIGHT_TIMEOUT_S,
    _clean_session_environment,
)
from alphaapollo.reasoning.agents.external.agents._pi.stream import _numbered_json_lines


@dataclass(frozen=True, slots=True)
class PiConfiguredDefaultIdentity:
    """Provider/model selected by Pi without a CLI identity override."""

    provider: str
    model: str
    thinking: str


def probe_pi_cli_version(cli: str = "pi") -> str:
    """Return the exact version reported by the Pi executable used for a run."""

    try:
        completed = subprocess.run(
            [cli, "--version"],
            capture_output=True,
            check=False,
            encoding="utf-8",
            text=True,
            timeout=_PREFLIGHT_TIMEOUT_S,
        )
    except (OSError, subprocess.TimeoutExpired, UnicodeError) as exc:
        raise RuntimeError("could not query the Pi CLI version") from exc
    if completed.returncode != 0:
        raise RuntimeError(f"Pi CLI version probe exited with code {completed.returncode}")
    version = completed.stdout.strip()
    if not version:
        raise RuntimeError("Pi CLI version probe returned empty output")
    return version


def _probe_pi_rpc_state(
    cli: str,
    *,
    provider: str | None = None,
    model: str | None = None,
    env: Mapping[str, str] | None = None,
) -> Mapping[str, Any]:
    request_id = "alphaapollo-configured-default"
    request = json.dumps({"id": request_id, "type": "get_state"}) + "\n"
    argv = [
        cli,
        "--mode",
        "rpc",
        "--no-session",
        "--no-approve",
        "--no-builtin-tools",
        "--no-extensions",
        "--no-skills",
        "--no-prompt-templates",
        "--no-context-files",
    ]
    if provider is not None and model is not None:
        argv.extend(("--provider", provider, "--model", model))
    try:
        # Runtime tasks use fresh workspaces. Do not read this checkout's Pi settings.
        with tempfile.TemporaryDirectory(prefix="alphaapollo-pi-default-") as workspace:
            completed = subprocess.run(
                argv,
                input=request,
                capture_output=True,
                check=False,
                cwd=workspace,
                encoding="utf-8",
                text=True,
                timeout=_PREFLIGHT_TIMEOUT_S,
                env=_clean_session_environment(env) if env is not None else None,
            )
    except (OSError, subprocess.TimeoutExpired, UnicodeError) as exc:
        raise RuntimeError("could not query Pi's model state") from exc
    if completed.returncode != 0:
        raise RuntimeError(f"Pi model state probe exited with code {completed.returncode}")

    response: Mapping[str, Any] | None = None
    for _, line in _numbered_json_lines(completed.stdout):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise RuntimeError("Pi model state probe returned invalid JSON") from exc
        if not isinstance(record, Mapping):
            raise RuntimeError("Pi model state probe returned a non-object record")
        if record.get("id") == request_id and record.get("command") == "get_state":
            response = record
    if response is None or response.get("success") is not True:
        raise RuntimeError("Pi model state probe returned no successful state response")
    data = response.get("data")
    if not isinstance(data, Mapping):
        raise RuntimeError("Pi model state probe omitted session state")
    if data.get("messageCount") != 0 or data.get("pendingMessageCount") != 0:
        raise RuntimeError("Pi model state probe unexpectedly created model messages")
    return data


def probe_pi_configured_default(cli: str = "pi") -> PiConfiguredDefaultIdentity:
    """Resolve Pi's configured default with an RPC state query and no model request."""
    data = _probe_pi_rpc_state(cli)
    model = data.get("model")
    if not isinstance(model, Mapping):
        raise RuntimeError("Pi configured-default probe resolved no model")
    provider = model.get("provider")
    model_id = model.get("id")
    thinking = data.get("thinkingLevel")
    for name, value in (
        ("provider", provider),
        ("model", model_id),
        ("thinking", thinking),
    ):
        if not isinstance(value, str) or not value.strip():
            raise RuntimeError(f"Pi configured-default probe omitted {name}")
    return PiConfiguredDefaultIdentity(
        provider=provider.strip(),
        model=model_id.strip(),
        thinking=thinking.strip(),
    )


def probe_pi_model_api(
    *, provider: str, model: str, env: Mapping[str, str], cli: str = "pi"
) -> str:
    """Read the API Pi selects for an explicit model without sending any prompt."""
    selected = _probe_pi_rpc_state(cli, provider=provider, model=model, env=env).get("model")
    if (
        not isinstance(selected, Mapping)
        or selected.get("provider") != provider
        or selected.get("id") != model.removeprefix(f"{provider}/")
    ):
        raise ValueError(f"Pi did not resolve the configured model {model!r} for {provider!r}")
    api = selected.get("api")
    if not isinstance(api, str) or not api:
        raise ValueError(f"Pi did not report the API for model {model!r}")
    return api
