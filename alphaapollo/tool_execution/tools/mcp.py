"""Apollo tool selection and feedback policy over the Core MCP transport."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from alphacore.execution.tools import mcp as _owner
from mcp.server.lowlevel import Server

from alphaapollo.tool_execution.environments.default.bridge import ToolBridgeResult
from alphaapollo.tool_execution.environments.default.environment import ToolBridge
from alphaapollo.tool_execution.environments.default.projection import MAX_OBSERVATION_STREAM_BYTES
from alphaapollo.tool_execution.tools.base import (
    PUBLIC_TOOL_IDS,
    TOOL_RESULT_FEEDBACK_MODES,
    ExecutionContext,
    ToolSpec,
    get_tool_spec,
)

__all__ = ["ResolvedMCPTools", "build_mcp_server", "build_resolved_mcp_server"]


_INSTRUCTIONS = (
    "AlphaApollo tools. Calls use the configured execution bridge, policy, "
    "allowlist, budget, and artifact lifecycle. On failure, inspect the original "
    "error fields and follow deterministic guidance when the result provides it."
)

_RECOVERY_BY_ERROR_CODE = {
    "budget_exhausted": (
        "The tool-call budget is exhausted; do not retry this call. Use the available "
        "results and provide the best final answer."
    ),
    "tool_budget_exhausted": (
        "The tool-call budget is exhausted; do not retry this call. Use the available "
        "results and provide the best final answer."
    ),
    "execution_cancelled": (
        "The call was cancelled; do not assume partial output is complete. Retry only if "
        "budget remains and the cancellation cause is resolved."
    ),
    "execution_timeout": (
        "The call timed out; reduce the workload or request a shorter bounded operation "
        "before retrying. A requested timeout cannot extend the system limit."
    ),
}


class ResolvedMCPTools(_owner.ResolvedMCPTools):
    """Apollo catalog selection over Core's immutable explicit transport record."""

    def __init__(self, tool_ids: Sequence[str] = PUBLIC_TOOL_IDS, *, specs=None):
        if isinstance(tool_ids, (str, bytes)) or not tool_ids:
            raise ValueError("tool_ids must be a non-empty sequence of tool ids")
        if specs is None:
            specs = tuple(get_tool_spec(str(tool_id)) for tool_id in tool_ids)
        super().__init__(tool_ids, specs=specs)


def build_mcp_server(
    bridge: ToolBridge,
    context: ExecutionContext,
    *,
    tool_ids: Sequence[str] = PUBLIC_TOOL_IDS,
    specs: Sequence[ToolSpec] | None = None,
    failure_guidance: Mapping[str, str] | None = None,
    tool_result_feedback: str = "guided",
    name: str = "alphaapollo",
    max_stream_bytes: int | None = MAX_OBSERVATION_STREAM_BYTES,
) -> Server:
    """Resolve the public workspace/default API, then register its selected tools."""

    return build_resolved_mcp_server(
        bridge,
        context,
        tools=ResolvedMCPTools(tool_ids, specs=specs),
        failure_guidance=failure_guidance,
        tool_result_feedback=tool_result_feedback,
        max_stream_bytes=max_stream_bytes,
        name=name,
    )


def build_resolved_mcp_server(
    bridge: ToolBridge,
    context: ExecutionContext,
    *,
    tools: ResolvedMCPTools,
    failure_guidance: Mapping[str, str] | None = None,
    tool_result_feedback: str = "guided",
    max_stream_bytes: int | None = MAX_OBSERVATION_STREAM_BYTES,
    name: str = "alphaapollo",
) -> Server:
    """Register an already resolved catalog without probing or selecting tools."""

    if not isinstance(tools, ResolvedMCPTools):
        raise TypeError("tools must be a ResolvedMCPTools selection")
    if tool_result_feedback not in TOOL_RESULT_FEEDBACK_MODES:
        raise ValueError(
            "tool_result_feedback must be one of "
            f"{list(TOOL_RESULT_FEEDBACK_MODES)!r}, got {tool_result_feedback!r}"
        )
    if failure_guidance is not None and not isinstance(failure_guidance, Mapping):
        raise TypeError("failure_guidance must be a mapping when provided")
    guidance_by_id = dict(failure_guidance or {})
    if tool_result_feedback == "raw" and guidance_by_id:
        raise ValueError("raw tool_result_feedback cannot include failure_guidance")
    if any(
        not isinstance(tool_id, str) or not isinstance(guidance, str) or not guidance.strip()
        for tool_id, guidance in guidance_by_id.items()
    ):
        raise ValueError("failure_guidance requires non-empty tool ids and messages")
    unknown_guidance = sorted(set(guidance_by_id) - {spec.tool_id for spec in tools.specs})
    if unknown_guidance:
        raise ValueError(f"failure_guidance contains unselected tool ids: {unknown_guidance}")

    def project_result(result: Any, tool_id: str) -> dict[str, Any]:
        # Apollo owns stream ceilings and deterministic feedback. Remote results
        # already own their projection and receive no default-environment kwargs.
        payload = (
            result.observation_payload(max_stream_bytes=max_stream_bytes)
            if isinstance(result, ToolBridgeResult)
            else result.observation_payload()
        )
        guidance = (
            _failure_guidance(payload, tool_id, guidance_by_id)
            if tool_result_feedback == "guided"
            else None
        )
        if guidance is not None:
            payload["guidance"] = guidance
        return payload

    return _owner.build_resolved_mcp_server(
        bridge,
        context,
        tools=tools,
        result_projector=project_result,
        instructions=_INSTRUCTIONS,
        name=name,
    )


def _failure_guidance(
    payload: Mapping[str, Any],
    tool_id: str,
    guidance_by_id: Mapping[str, str],
) -> str | None:
    """Prefer error-specific retry policy, then fall back to tool usage guidance."""

    if payload.get("ok") is not False:
        return None
    error = payload.get("error")
    code = error.get("code") if isinstance(error, Mapping) else None
    if isinstance(code, str) and code in _RECOVERY_BY_ERROR_CODE:
        return _RECOVERY_BY_ERROR_CODE[code]
    return guidance_by_id.get(tool_id)


def __getattr__(name):
    return getattr(_owner, name)
