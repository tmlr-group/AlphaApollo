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

"""Native and external Runtime resource validation."""

from __future__ import annotations

import math
import threading
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from alphaapollo.reasoning.agents.external_agent_runtime import ENVIRONMENT_MODES
from alphaapollo.records._json import _freeze_json_mapping
from alphaapollo.workflows.config import (
    ConfigError,
    ResourceConfig,
    _closed_options,
    _non_empty_string,
    _positive_int,
)
from alphaapollo.workflows.setup._runtime.backends import _validate_backend_options
from alphaapollo.workflows.setup._runtime.specs import (
    _MATH_TOOL_AGENTS,
    _configured_runtime_tools,
    _external_agents,
    _ResolvedRuntime,
)


def _validate_common_external_session_options(
    options: Mapping[str, Any],
    session: dict[str, Any],
    tool_ids: Sequence[str],
    *,
    where: str,
    environment_backed: bool,
    mode: str,
) -> None:
    if options.get("candidate_file") is not None and environment_backed:
        raise ConfigError(f"{where}.options.candidate_file requires environment.type 'none'")
    _validate_workspace_tool_grant(
        options,
        session,
        tool_ids,
        where=where,
        environment_backed=environment_backed,
        mode=mode,
    )
    if "tool_result_feedback" in options and not tool_ids:
        raise ConfigError(
            f"{where}.options.tool_result_feedback requires at least one AlphaApollo tool"
        )
    if "max_observation_stream_bytes" in options:
        _positive_int(
            options["max_observation_stream_bytes"],
            f"{where}.options.max_observation_stream_bytes",
        )
        if environment_backed or mode == "final_response_with_tools":
            raise ConfigError(
                f"{where}.options.max_observation_stream_bytes requires a direct MCP bridge; "
                "Runtime-owned projections must configure their owning Environment or tool socket"
            )
        if not tool_ids:
            raise ConfigError(
                f"{where}.options.max_observation_stream_bytes requires AlphaApollo tool grants"
            )
    if options["agent"] == "served" and not (environment_backed and mode == "tool_loop"):
        raise ConfigError(f"{where} agent 'served' requires an Environment-owned tool loop")
    if options.get("reuse_session", False):
        if options["agent"] not in {"codex", "pi"}:
            raise ConfigError(
                f"{where}.options.reuse_session is supported for agents 'codex' and 'pi'"
            )
        session["continuation"] = True


def _validate_sampling_options(raw_sampling: object, *, where: str) -> dict[str, Any]:
    sampling = _closed_options(
        raw_sampling,
        allowed={
            "temperature",
            "max_tokens",
            "top_p",
            "seed",
            "tool_choice",
            "provider_options",
        },
        required=set(),
        where=f"{where}.options.sampling",
    )
    temperature = sampling.get("temperature", 0.6)
    if (
        isinstance(temperature, bool)
        or not isinstance(temperature, (int, float))
        or not math.isfinite(temperature)
        or temperature < 0
    ):
        raise ConfigError(f"{where}.options.sampling.temperature must be finite and non-negative")
    top_p = sampling.get("top_p", 1.0)
    if (
        isinstance(top_p, bool)
        or not isinstance(top_p, (int, float))
        or not math.isfinite(top_p)
        or not 0.0 < top_p <= 1.0
    ):
        raise ConfigError(f"{where}.options.sampling.top_p must be in (0, 1]")
    max_tokens = _positive_int(
        sampling.get("max_tokens", 4096), f"{where}.options.sampling.max_tokens"
    )
    seed = sampling.get("seed")
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
        raise ConfigError(f"{where}.options.sampling.seed must be an int or null")
    tool_choice = sampling.get("tool_choice")
    if tool_choice is not None:
        _non_empty_string(tool_choice, f"{where}.options.sampling.tool_choice")
    provider_options = sampling.get("provider_options", {})
    if not isinstance(provider_options, Mapping):
        raise ConfigError(f"{where}.options.sampling.provider_options must be a mapping")
    return {
        "temperature": temperature,
        "max_tokens": max_tokens,
        "top_p": top_p,
        "seed": seed,
        "tool_choice": tool_choice,
        "provider_options": provider_options,
    }


def _validate_local_profile_constraints(
    profile: Mapping[str, Any],
    *,
    options: Mapping[str, Any],
    sampling: Mapping[str, Any],
    max_turns: int,
) -> None:
    from types import SimpleNamespace

    from alphaapollo.reasoning.agents.model.local import bounded, validate_request

    provider_options = sampling["provider_options"]
    tool_choice = sampling["tool_choice"]
    max_tokens = sampling["max_tokens"]
    try:
        if provider_options or tool_choice is not None:
            raise ValueError(
                "local profile supports declared sampling fields only; "
                "remove provider_options/tool_choice"
            )
        bounded(max_turns, profile["limits"]["turns"], "max_turns")
        validate_request(
            profile, options["model"], SimpleNamespace(max_tokens=max_tokens), provider_options
        )
        if options.get("tools") and profile.get("mode") not in {
            "read_only_tools",
            "scoped_tools",
            "approved_python",
        }:
            raise ValueError("local profile does not support tools")
    except ValueError as exc:
        raise ConfigError(str(exc)) from exc


def _validate_runtime_resource(name: str, resource: ResourceConfig) -> _ResolvedRuntime:
    where = f"runtime {name!r}"
    if resource.type == "external":
        return _validate_external_runtime_resource(resource, where=where)
    if resource.type != "alphaapollo":
        raise ConfigError(
            f"{where}.type must be 'alphaapollo' or 'external', got {resource.type!r}"
        )
    options = _closed_options(
        resource.options,
        allowed={
            "backend",
            "model",
            "sampling",
            "max_turns",
            "tools",
            "image_history_messages",
        },
        required={"backend", "model"},
        where=f"{where}.options",
    )
    _non_empty_string(options["model"], f"{where}.options.model")
    max_turns = options.get("max_turns", 6)
    _positive_int(max_turns, f"{where}.options.max_turns")
    image_history_messages = options.get("image_history_messages")
    if image_history_messages is not None:
        _positive_int(image_history_messages, f"{where}.options.image_history_messages")
    _configured_runtime_tools(resource, where=where)
    sampling = _validate_sampling_options(options.get("sampling", {}), where=where)
    backend = _validate_backend_options(options["backend"], where=f"{where}.options.backend")
    profile = backend.options.get("local_profile")
    if profile is not None:
        _validate_local_profile_constraints(
            profile,
            options=options,
            sampling=sampling,
            max_turns=max_turns,
        )
    options.update(max_turns=max_turns, image_history_messages=image_history_messages)
    options["sampling"] = sampling
    return _ResolvedRuntime(resource, _freeze_json_mapping(options, f"{where}.options"), backend)


def _validate_external_runtime_resource(
    resource: ResourceConfig, *, where: str
) -> _ResolvedRuntime:
    """Validate one external agent runtime without importing its session module."""

    options = _closed_options(
        resource.options,
        allowed={
            "agent",
            "model",
            "concurrency",
            "workspace_root",
            "workspace_binding_identity",
            "keep_workspaces",
            "candidate_file",
            "workspace_tool_image",
            "reuse_workspace",
            "post_termination_grace_s",
            "session",
            "tools",
            "reuse_session",
            "tool_result_feedback",
            "max_observation_stream_bytes",
            "environment_mode",
        },
        required={"agent", "model"},
        where=f"{where}.options",
    )
    agent = _non_empty_string(options["agent"], f"{where}.options.agent")
    if agent not in _external_agents():
        raise ConfigError(
            f"{where}.options.agent must be one of {sorted(_external_agents())}, got {agent!r}"
        )
    _non_empty_string(options["model"], f"{where}.options.model")
    if options.get("environment_mode", "tool_loop") not in ENVIRONMENT_MODES:
        raise ConfigError(f"{where}.options.environment_mode must be one of {ENVIRONMENT_MODES}")
    if (
        options.get("environment_mode") == "final_response_with_tools"
        and agent not in _MATH_TOOL_AGENTS
    ):
        raise ConfigError(
            f"{where} final_response_with_tools currently supports {_MATH_TOOL_AGENTS}"
        )
    _positive_int(options.get("concurrency", 1), f"{where}.options.concurrency")
    if "max_observation_stream_bytes" in options:
        _positive_int(
            options["max_observation_stream_bytes"],
            f"{where}.options.max_observation_stream_bytes",
        )
    workspace_root = options.get("workspace_root")
    if workspace_root is not None:
        _non_empty_string(workspace_root, f"{where}.options.workspace_root")
    candidate_file = options.get("candidate_file")
    if options.get("workspace_tool_image") is not None:
        from alphaapollo.reasoning.agents.external.bridge.workspace_tools import (
            validate_workspace_tool_image,
        )

        try:
            validate_workspace_tool_image(options["workspace_tool_image"])
        except ValueError as exc:
            raise ConfigError(f"{where}.options.{exc}") from exc
    if candidate_file is not None:
        _non_empty_string(candidate_file, f"{where}.options.candidate_file")
        if candidate_file in {".", ".."} or Path(candidate_file).name != candidate_file:
            raise ConfigError(f"{where}.options.candidate_file must be a workspace filename")
    if not isinstance(options.get("keep_workspaces", False), bool):
        raise ConfigError(f"{where}.options.keep_workspaces must be a bool")
    if not isinstance(options.get("reuse_workspace", False), bool):
        raise ConfigError(f"{where}.options.reuse_workspace must be a bool")
    grace = options.get("post_termination_grace_s", 30)
    if (
        isinstance(grace, bool)
        or not isinstance(grace, (int, float))
        or not 0 <= grace <= threading.TIMEOUT_MAX
        or not math.isfinite(grace)
    ):
        raise ConfigError(
            f"{where}.options.post_termination_grace_s must be a finite number "
            f"between 0 and {threading.TIMEOUT_MAX}"
        )
    if not isinstance(options.get("reuse_session", False), bool):
        raise ConfigError(f"{where}.options.reuse_session must be a bool")
    if options.get("reuse_session", False) and not options.get("reuse_workspace", False):
        raise ConfigError(f"{where}.options.reuse_session requires reuse_workspace")
    if options.get("reuse_session", False) and agent not in {"codex", "pi"}:
        raise ConfigError(f"{where}.options.reuse_session is supported for agents 'codex' and 'pi'")
    if not isinstance(options.get("session", {}), Mapping):
        raise ConfigError(f"{where}.options.session must be a mapping")
    from alphaapollo.tool_execution.tools.base import TOOL_RESULT_FEEDBACK_MODES

    tool_result_feedback = options.get("tool_result_feedback", "guided")
    if tool_result_feedback not in TOOL_RESULT_FEEDBACK_MODES:
        raise ConfigError(
            f"{where}.options.tool_result_feedback must be one of "
            f"{list(TOOL_RESULT_FEEDBACK_MODES)!r}"
        )
    _configured_runtime_tools(resource, where=where)
    options.update(
        concurrency=options.get("concurrency", 1),
        workspace_root=workspace_root,
        keep_workspaces=options.get("keep_workspaces", False),
        reuse_workspace=options.get("reuse_workspace", False),
        post_termination_grace_s=grace,
        reuse_session=options.get("reuse_session", False),
        environment_mode=options.get("environment_mode", "tool_loop"),
        tool_result_feedback=tool_result_feedback,
    )
    return _ResolvedRuntime(resource, _freeze_json_mapping(options, f"{where}.options"))


#: AlphaApollo workspace tools that can create or change a file.
_CANDIDATE_WRITING_TOOLS = frozenset({"write", "edit", "bash", "python_execute"})


def _validate_workspace_tool_grant(
    options: Mapping[str, Any],
    session: Mapping[str, Any],
    tool_ids: Sequence[str],
    *,
    where: str,
    environment_backed: bool,
    mode: str,
) -> None:
    """Check that granted workspace tools can reach the task workspace they need."""

    direct = not environment_backed and mode != "final_response_with_tools"
    image = options.get("workspace_tool_image")
    if (
        image is None
        and direct
        and options.get("candidate_file") is not None
        and session.get("tool_mode") == "no_builtin"
        and any(tool in _CANDIDATE_WRITING_TOOLS for tool in tool_ids)
    ):
        # Without built-in tools the agent writes only through the granted tools,
        # whose default sandbox does not share the task workspace: the candidate
        # file could never appear where it is read.
        raise ConfigError(
            f"{where}.options.candidate_file with tool_mode 'no_builtin' requires "
            f"{where}.options.workspace_tool_image: the granted file/shell tools otherwise "
            "run in a sandbox that does not share the task workspace. For the ALE recipe, "
            "export ALE_WORKSPACE_TOOL_IMAGE=sha256:<local image ID> and re-run "
            "prepare_math (the value is resolved when the run is prepared)"
        )
    if image is not None:
        from alphaapollo.tool_execution.tools.base import PUBLIC_TOOL_IDS

        if not direct or not any(
            tool in PUBLIC_TOOL_IDS or tool == "python_execute" for tool in tool_ids
        ):
            raise ConfigError(
                f"{where}.options.workspace_tool_image requires direct workspace tools"
            )
