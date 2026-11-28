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

"""External-agent session option resolution, probing, and MCP bridge wiring."""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from typing import Any

from alphaapollo.reasoning.agents.external_agent_runtime import FINAL_RESPONSE_MODES
from alphaapollo.records._json import _thaw_json
from alphaapollo.workflows.config import ConfigError, ResourceConfig, _positive_int
from alphaapollo.workflows.setup import lifecycle as lifecycle_resources
from alphaapollo.workflows.setup._runtime.specs import (
    _MATH_TOOL_AGENTS,
    _external_agents,
    _uses_pi_configured_default,
)


def _probe_external_session(agent: str, options: Mapping[str, Any], *, where: str) -> None:
    from alphaapollo.reasoning.agents.external import session_factory

    try:
        session = session_factory(agent, _thaw_json(options))()
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"{where} cannot configure the {agent!r} session: {exc}") from exc
    lifecycle_resources._shutdown_resources((session,))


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
    if options.get("workspace_tool_image") is not None:
        from alphaapollo.tool_execution.tools.base import PUBLIC_TOOL_IDS

        if (
            environment_backed
            or mode == "final_response_with_tools"
            or not any(tool in PUBLIC_TOOL_IDS or tool == "python_execute" for tool in tool_ids)
        ):
            raise ConfigError(
                f"{where}.options.workspace_tool_image requires direct workspace tools"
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


def _validate_codex_final_response_overrides(session: Mapping[str, Any], *, where: str) -> None:
    overrides = session.get("config_overrides", ())
    if isinstance(overrides, (str, bytes)) or not isinstance(overrides, Sequence):
        raise ConfigError(f"{where} final_response config_overrides must be a sequence")
    for override in overrides:
        key = override.partition("=")[0].strip() if isinstance(override, str) else ""
        if key not in {
            "model_provider",
            "model_reasoning_effort",
            "model_reasoning_summary",
        } and not key.startswith("model_providers."):
            raise ConfigError(
                f"{where} final_response config_overrides only support provider routing "
                "and reasoning settings; model and native instructions/tools are fixed"
            )


def _apply_final_response_session_options(
    options: Mapping[str, Any],
    session: dict[str, Any],
    tool_ids: Sequence[str],
    *,
    where: str,
    environment_backed: bool,
    mode: str,
) -> bool:
    """Validate and normalize ``final_response`` modes; return True if session is complete."""

    agent = options["agent"]
    if not environment_backed:
        raise ConfigError(f"{where} final_response mode requires an Environment")
    if agent not in {"codex", "claude_code", "pi", "codex_via_pi"}:
        raise ConfigError(f"{where} final_response mode requires a registered non-fake session")
    if mode == "final_response" and tool_ids:
        raise ConfigError(
            f"{where} final_response mode keeps native tools; AlphaApollo tools are unsupported"
        )
    if mode == "final_response_with_tools":
        from alphaapollo.reasoning.agents.external.bridge.mcp_config import (
            resolve_bridge_tool_specs,
        )

        if agent not in _MATH_TOOL_AGENTS:
            raise ConfigError(
                f"{where} final_response_with_tools currently supports {_MATH_TOOL_AGENTS}"
            )
        if not tool_ids:
            raise ConfigError(
                f"{where} final_response_with_tools requires explicit public Apollo tools"
            )
        try:
            resolve_bridge_tool_specs(tool_ids)
        except KeyError as exc:
            raise ConfigError(
                f"{where} final_response_with_tools requires explicit public Apollo tools"
            ) from exc
    if session.get("extra_args"):
        raise ConfigError(
            f"{where} final_response mode does not support session.extra_args; "
            "use declared session options to preserve model, prompt, and tool controls"
        )
    if agent == "codex":
        _validate_codex_final_response_overrides(session, where=where)
    if mode == "final_response" and (
        (agent == "claude_code" and session.get("tools") is not None)
        or (
            agent in {"pi", "codex_via_pi"}
            and (session.get("tool_mode", "default") != "default" or session.get("tools"))
        )
    ):
        raise ConfigError(f"{where} final_response mode requires the native session tool defaults")
    if mode == "final_response_with_tools" and agent == "claude_code":
        if session.get("safe_mode") is True:
            raise ConfigError(f"{where} safe_mode disables the required Apollo MCP server")
        if session.get("tools") not in (None, (), []):
            raise ConfigError(f"{where} native tools must be empty in the Apollo Math tool mode")
        session.setdefault("safe_mode", False)
        session.setdefault("permission_mode", "dontAsk")
        session["tools"] = ()
    elif mode == "final_response_with_tools" and agent == "pi":
        if session.get("tool_mode", "no_builtin") != "no_builtin" or session.get("tools"):
            raise ConfigError(
                f"{where} tool_mode must be 'no_builtin' without native tool selections "
                "in the Apollo Math tool mode"
            )
        session["tool_mode"] = "no_builtin"
    if session.get("model") not in (None, options["model"]):
        raise ConfigError(
            f"{where}.options.model and {where}.options.session.model must match "
            f"in final_response mode ({options['model']!r} != {session.get('model')!r})"
        )
    session["model"] = options["model"]
    return mode == "final_response"


def _apply_external_session_model_and_app_server(
    options: Mapping[str, Any],
    session: dict[str, Any],
    tool_ids: Sequence[str],
    *,
    where: str,
    environment_backed: bool,
) -> bool:
    """Align runtime/session model fields and configure ``codex_app_server`` if selected."""

    agent = options["agent"]
    runtime_model = options["model"]
    session_model = session.get("model")
    if session_model is not None and session_model != runtime_model:
        raise ConfigError(
            f"{where}.options.model and {where}.options.session.model must match for "
            f"agent {agent!r} ({runtime_model!r} != {session_model!r})"
        )
    if (
        agent != "fake"
        and not _uses_pi_configured_default(options)
        and runtime_model not in {"default", "Codex CLI default"}
    ):
        session["model"] = runtime_model
    if agent == "codex_app_server":
        if not environment_backed or not tool_ids:
            raise ConfigError(f"{where} codex_app_server requires Environment-owned tools")
        if options.get("reuse_workspace", False):
            raise ConfigError(f"{where} codex_app_server requires a fresh workspace per episode")
        if "tools" in session:
            raise ConfigError(f"{where} declare tools in options.tools, not options.session.tools")
        session["model"] = options["model"]
        session["tools"] = tuple(tool_ids)
        # This session dispatches dynamic calls through the Environment socket
        # directly. It must not also expose an MCP copy of the same tools.
        return True
    if agent == "codex_via_pi":
        session["model"] = runtime_model
    return False


def _apply_environment_tool_loop_session_options(
    options: Mapping[str, Any],
    session: dict[str, Any],
    tool_ids: Sequence[str],
    *,
    where: str,
) -> bool:
    """Enforce exclusive Environment-owned tool isolation; return True if session is complete."""

    agent = options["agent"]
    if agent == "claude_code":
        native_tools = session.get("tools")
        if native_tools not in (None, (), []):
            raise ConfigError(
                f"{where}.options.session.tools must be empty when an Environment "
                "owns external-agent tools"
            )
        session["tools"] = ()
        if tool_ids:
            # --safe-mode would drop the bridge; dontAsk denies anything
            # outside the exact Environment grant approved below.
            if session.get("safe_mode") is True:
                raise ConfigError(f"{where} safe_mode disables the Environment's MCP bridge")
            session.setdefault("safe_mode", False)
            session.setdefault("permission_mode", "dontAsk")
    elif agent in {"pi", "codex_via_pi"}:
        # The Environment owns the complete tool surface, including image
        # delivery. Native tools or extra servers would expose host access
        # outside its grants; CLI arguments can override the isolation flags.
        for key in ("tools", "extra_args", "mcp_servers"):
            if session.get(key):
                raise ConfigError(
                    f"{where}.options.session.{key} must be empty when an "
                    "Environment owns Pi's tools; use options.tools for grants"
                )
        required_mode = "no_builtin" if tool_ids else "none"
        tool_mode = session.get("tool_mode", required_mode)
        if tool_mode != required_mode:
            raise ConfigError(
                f"{where}.options.session.tool_mode must be {required_mode!r} when an "
                "Environment owns external-agent tools"
            )
        session["tool_mode"] = tool_mode
        isolation = session.get("isolate_discovery", True)
        if isolation is not True:
            raise ConfigError(
                f"{where}.options.session.isolate_discovery must be true when an "
                "Environment owns Pi's tools"
            )
        session["isolate_discovery"] = True
    elif agent == "agy":
        # agy runs behind a deny-all hook and a filesystem sandbox; its only
        # built-in tool is view_file restricted to agy's saved images, and
        # the Environment bridge is its only MCP server, so no other server
        # or raw argument may be added.
        for key in ("extra_args", "mcp_servers", "mcp_tools"):
            if session.get(key):
                raise ConfigError(
                    f"{where}.options.session.{key} must be empty when an "
                    "Environment owns agy's tools; use options.tools for grants"
                )
        if not tool_ids:
            raise ConfigError(f"{where} agent 'agy' requires Environment-owned tools")
    elif agent == "codex":
        pass  # Native tool activity is recorded separately from Environment steps.
    elif agent == "served":
        # The outside agent reaches this Environment only through
        # bridge.served_relay; no Apollo-declared server or native tool exists.
        for key in ("tools", "extra_args", "mcp_servers"):
            if session.get(key):
                raise ConfigError(f"{where}.options.session.{key} must be empty for a served agent")
        return True
    elif agent == "fake":
        if tool_ids:
            raise ConfigError(
                f"{where} cannot grant Environment-owned tools to the scripted fake agent"
            )
    else:
        raise ConfigError(
            f"{where} agent {agent!r} has no verified exclusive Environment tool mode"
        )
    return False


def _attach_mcp_bridge_server(
    options: Mapping[str, Any],
    session: dict[str, Any],
    tool_ids: Sequence[str],
    *,
    where: str,
    environment_backed: bool,
    tool_result_feedback: str,
    mode: str,
) -> None:
    from alphaapollo.reasoning.agents.external.bridge.mcp_config import (
        BRIDGE_SERVER_NAME,
        alphaapollo_bridge,
    )

    declared = dict(session.get("mcp_servers") or {})
    if BRIDGE_SERVER_NAME in declared:
        raise ConfigError(
            f"{where}.options grants tools and also declares an "
            f"{BRIDGE_SERVER_NAME!r} MCP server; declare one or the other"
        )
    if mode == "final_response_with_tools":
        from alphaapollo.reasoning.agents.external.bridge.tool_socket import TOOL_SOCKET_NAME

        declared[BRIDGE_SERVER_NAME] = alphaapollo_bridge(
            tool_ids=tool_ids,
            tool_socket=TOOL_SOCKET_NAME,
            tool_result_feedback=tool_result_feedback,
        )
    elif environment_backed:
        from alphaapollo.reasoning.agents.external.bridge.environment_socket import (
            ENVIRONMENT_SOCKET_NAME,
        )

        declared[BRIDGE_SERVER_NAME] = alphaapollo_bridge(
            tool_ids=tool_ids,
            environment_socket=ENVIRONMENT_SOCKET_NAME,
            tool_result_feedback=tool_result_feedback,
        )
    else:
        from alphaapollo.domains.math.tools import math_bridge_limits
        from alphaapollo.tool_execution.tools.web import web_environment

        timeout_s, max_tool_calls = math_bridge_limits(tool_ids)
        bridge = alphaapollo_bridge(
            tool_ids=tool_ids,
            timeout_s=timeout_s,
            max_tool_calls=max_tool_calls,
            tool_result_feedback=tool_result_feedback,
            max_observation_stream_bytes=options.get("max_observation_stream_bytes"),
            **(
                {"workspace_tool_image": options["workspace_tool_image"]}
                if options.get("workspace_tool_image") is not None
                else {}
            ),
        )
        bridge["env"] = _merge_bridge_environment(
            bridge["env"],
            _math_bridge_environment(tool_ids),
        )
        try:
            bridge["env"] = _merge_bridge_environment(bridge["env"], web_environment(tool_ids))
        except ValueError as exc:
            raise ConfigError(f"{where} web tools: {exc}") from exc
        declared[BRIDGE_SERVER_NAME] = bridge
    if options["agent"] == "codex" or (
        options["agent"] == "claude_code"
        and (mode == "final_response_with_tools" or (environment_backed and mode == "tool_loop"))
    ):
        configured_approvals = session.get("mcp_auto_approve_tools")
        if configured_approvals is not None and not isinstance(configured_approvals, Mapping):
            raise ConfigError(f"{where}.options.session.mcp_auto_approve_tools must be a mapping")
        approvals = dict(configured_approvals or {})
        configured_bridge_tools = approvals.get(BRIDGE_SERVER_NAME)
        if configured_bridge_tools is not None:
            if isinstance(configured_bridge_tools, (str, bytes)) or not isinstance(
                configured_bridge_tools, Sequence
            ):
                raise ConfigError(
                    f"{where}.options.session.mcp_auto_approve_tools"
                    f".{BRIDGE_SERVER_NAME} must be a sequence"
                )
            if tuple(configured_bridge_tools) != tuple(tool_ids):
                raise ConfigError(
                    f"{where}.options.session.mcp_auto_approve_tools"
                    f".{BRIDGE_SERVER_NAME} must match the granted tool ids"
                )
        approvals[BRIDGE_SERVER_NAME] = list(tool_ids)
        session["mcp_auto_approve_tools"] = approvals
    session["mcp_servers"] = declared


def _external_session_options(
    resource: ResourceConfig,
    tool_ids: Sequence[str],
    *,
    where: str,
    environment_backed: bool = False,
) -> dict[str, Any]:
    """Turn AlphaApollo tool grants into the MCP bridge that serves them.

    ``tools`` means the same thing for an external runtime as for a native one:
    these AlphaApollo tools, through the same catalog, policy, and sandbox. The
    difference is only how they reach the model, so the config stays symmetric
    and the bridge wiring is not something a recipe has to spell out.
    """

    from alphaapollo.reasoning.agents.external import session_defaults

    options = _thaw_json(resource.options)
    defaults = session_defaults(options["agent"]) if options["agent"] in _external_agents() else {}
    session = {**defaults, **options.get("session", {})}
    tool_result_feedback = options.get("tool_result_feedback", "guided")
    mode = options.get("environment_mode", "tool_loop")

    _validate_common_external_session_options(
        options,
        session,
        tool_ids,
        where=where,
        environment_backed=environment_backed,
        mode=mode,
    )
    if mode in FINAL_RESPONSE_MODES and _apply_final_response_session_options(
        options,
        session,
        tool_ids,
        where=where,
        environment_backed=environment_backed,
        mode=mode,
    ):
        return session
    if _apply_external_session_model_and_app_server(
        options,
        session,
        tool_ids,
        where=where,
        environment_backed=environment_backed,
    ):
        return session
    if (
        environment_backed
        and mode == "tool_loop"
        and _apply_environment_tool_loop_session_options(
            options,
            session,
            tool_ids,
            where=where,
        )
    ):
        return session
    if not tool_ids:
        return session
    _attach_mcp_bridge_server(
        options,
        session,
        tool_ids,
        where=where,
        environment_backed=environment_backed,
        tool_result_feedback=tool_result_feedback,
        mode=mode,
    )
    return session


def _math_bridge_environment(tool_ids: Sequence[str]) -> dict[str, str]:
    """Forward only deployment settings needed by optional host math tools."""

    from alphaapollo.domains.math.tools import math_bridge_environment_names

    names = math_bridge_environment_names(tool_ids)
    return {name: os.environ[name] for name in names if os.environ.get(name)}


def _merge_bridge_environment(
    required: Mapping[str, str],
    forwarded: Mapping[str, str],
) -> dict[str, str]:
    """Retain bridge boot settings while adding allowlisted tool settings."""

    merged = dict(required)
    for name, value in forwarded.items():
        if name == "PYTHONPATH" and name in merged:
            entries = (*value.split(os.pathsep), *merged[name].split(os.pathsep))
            merged[name] = os.pathsep.join(dict.fromkeys(entry for entry in entries if entry))
        else:
            merged[name] = value
    return merged
