"""Connect model ingress to catalog and policy without starting execution."""

from __future__ import annotations

from typing import Any

from alphaapollo.common.execution.protocols import ExecutionContext, ToolError, ToolRequest
from alphaapollo.common.execution.tools.catalog import ToolCatalog
from alphaapollo.common.execution.tools.ingress import normalize
from alphaapollo.common.execution.tools.policy import ExecutionPolicy

ToolPreflightResult = ToolRequest | ToolError | None


def prepare_tool_request(
    payload: Any,
    context: ExecutionContext,
    *,
    catalog: ToolCatalog | None = None,
    policy: ExecutionPolicy | None = None,
) -> ToolPreflightResult:
    """Normalize, resolve, and authorize one call before sandbox acquisition."""
    normalized = normalize(payload)
    if normalized is None or isinstance(normalized, ToolError):
        return normalized

    active_catalog = catalog or ToolCatalog()
    spec = active_catalog.resolve(normalized)
    if isinstance(spec, ToolError):
        return spec

    denial = (policy or ExecutionPolicy()).authorize(normalized, context, spec)
    if denial is not None:
        return denial
    return normalized


__all__ = ["ToolPreflightResult", "prepare_tool_request"]
