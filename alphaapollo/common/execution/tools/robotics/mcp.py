# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""MCP-backed adapters for provider-neutral robotics contracts.

The module depends on a narrow client protocol instead of FastMCP. Client
creation and transport ownership stay at the composition root, while these
adapters normalize ``call_tool`` results into the core provider records.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from alphaapollo.common.execution.robotics import RobotAction
from alphaapollo.common.execution.tools.robotics.perception import (
    PerceptionProvider,
    PerceptionRequest,
    PerceptionResult,
)
from alphaapollo.common.execution.tools.robotics.vla import (
    VLAProvider,
    VLARequest,
    VLAResult,
)


class MCPProviderError(RuntimeError):
    """Raised when an MCP provider returns no usable structured result."""


@runtime_checkable
class MCPToolClient(Protocol):
    def call_tool(
        self,
        name: str,
        arguments: Mapping[str, Any],
        *,
        timeout_s: float | None = None,
    ) -> object: ...


def _content_texts(value: object) -> list[str]:
    content = getattr(value, "content", None)
    texts: list[str] = []
    if isinstance(content, Sequence) and not isinstance(content, (str, bytes, bytearray)):
        for block in content:
            text = block.get("text") if isinstance(block, Mapping) else getattr(block, "text", None)
            if isinstance(text, str):
                texts.append(text)
    return texts


def _error_detail(texts: Sequence[str]) -> str:
    return " ".join(" ".join(text.split()) for text in texts if text.strip())[:300]


def _mapping_result(value: object) -> dict[str, Any]:
    if isinstance(value, Mapping):
        return dict(value)
    # A server-side tool exception arrives as isError=True whose text block may
    # itself be JSON; it must never parse as a successful structured result.
    if bool(getattr(value, "isError", False)) or bool(getattr(value, "is_error", False)):
        detail = _error_detail(_content_texts(value))
        raise MCPProviderError("MCP tool reported an error" + (f": {detail}" if detail else ""))
    for attribute in ("structured_content", "structuredContent"):
        structured = getattr(value, attribute, None)
        if isinstance(structured, Mapping):
            return dict(structured)
    content = getattr(value, "content", None)
    texts: list[str] = []
    if isinstance(content, Sequence) and not isinstance(content, (str, bytes, bytearray)):
        for block in content:
            text = block.get("text") if isinstance(block, Mapping) else getattr(block, "text", None)
            if not isinstance(text, str):
                continue
            texts.append(text)
            try:
                decoded = json.loads(text)
            except json.JSONDecodeError:
                continue
            if isinstance(decoded, Mapping):
                return dict(decoded)
    # A tool exception on the server side arrives as a plain error text block;
    # surface it, or the caller only ever sees this generic complaint.
    detail = _error_detail(texts)
    raise MCPProviderError(
        "MCP tool returned no structured mapping" + (f"; server said: {detail}" if detail else "")
    )


def _provider_fields(
    payload: Mapping[str, Any],
    *,
    default_provider: str,
    default_model: str | None,
) -> tuple[str, str | None, Mapping[str, Any]]:
    raw_metadata = payload.get("metadata", {})
    if not isinstance(raw_metadata, Mapping):
        raise MCPProviderError("metadata must be a mapping")
    metadata = dict(raw_metadata)
    reported_provider = payload.get("provider")
    reported_model = payload.get("model")
    if reported_provider is not None:
        metadata["reported_provider"] = reported_provider
    if reported_model is not None:
        metadata["reported_model"] = reported_model
    return default_provider, default_model, metadata


@dataclass(slots=True)
class MCPVLAProvider(VLAProvider):
    client: MCPToolClient
    provider: str
    model: str | None = None
    tool_name: str = "vla_act"

    def __post_init__(self) -> None:
        if not isinstance(self.client, MCPToolClient):
            raise TypeError("client must implement MCPToolClient")
        for name, value in (("provider", self.provider), ("tool_name", self.tool_name)):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be non-empty")
        if self.model is not None and (not isinstance(self.model, str) or not self.model.strip()):
            raise ValueError("model must be non-empty when provided")

    def predict(self, request: VLARequest) -> VLAResult:
        payload = _mapping_result(
            self.client.call_tool(
                self.tool_name,
                request.to_payload(),
                timeout_s=request.timeout_s,
            )
        )
        raw_actions = payload.get("actions")
        if not isinstance(raw_actions, Sequence) or isinstance(
            raw_actions,
            (str, bytes, bytearray),
        ):
            raise MCPProviderError("VLA MCP result must contain an actions sequence")
        provider, model, metadata = _provider_fields(
            payload,
            default_provider=self.provider,
            default_model=self.model,
        )
        actions: list[RobotAction] = []
        for index, raw_action in enumerate(raw_actions):
            if not isinstance(raw_action, Mapping):
                raise MCPProviderError(f"actions[{index}] must be a mapping")
            kind = raw_action.get("kind")
            arguments = raw_action.get("arguments", {})
            provenance = raw_action.get("provenance", {})
            if not isinstance(arguments, Mapping):
                raise MCPProviderError(f"actions[{index}].arguments must be a mapping")
            if not isinstance(provenance, Mapping):
                raise MCPProviderError(f"actions[{index}].provenance must be a mapping")
            normalized_provenance = dict(provenance)
            normalized_provenance.update({"provider": provider, "transport": "mcp"})
            if model is not None:
                normalized_provenance["model"] = model
            try:
                action = RobotAction(
                    kind=kind,
                    arguments=arguments,
                    provenance=normalized_provenance,
                )
            except (TypeError, ValueError) as exc:
                raise MCPProviderError(f"invalid actions[{index}]: {exc}") from exc
            actions.append(action)
        return VLAResult(
            actions=tuple(actions),
            provider=provider,
            model=model,
            metadata=metadata,
        )


@dataclass(slots=True)
class MCPPerceptionProvider(PerceptionProvider):
    client: MCPToolClient
    provider: str
    model: str | None = None
    segment_tool_name: str = "segment"
    detect_tool_name: str = "detect_objects"

    def __post_init__(self) -> None:
        if not isinstance(self.client, MCPToolClient):
            raise TypeError("client must implement MCPToolClient")
        for name, value in (
            ("provider", self.provider),
            ("segment_tool_name", self.segment_tool_name),
            ("detect_tool_name", self.detect_tool_name),
        ):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be non-empty")
        if self.model is not None and (not isinstance(self.model, str) or not self.model.strip()):
            raise ValueError("model must be non-empty when provided")

    def inspect(self, request: PerceptionRequest) -> PerceptionResult:
        tool_name = (
            self.segment_tool_name if request.operation == "segment" else self.detect_tool_name
        )
        payload = _mapping_result(
            self.client.call_tool(
                tool_name,
                request.to_payload(),
                timeout_s=request.timeout_s,
            )
        )
        raw_items = payload.get("items")
        if not isinstance(raw_items, Sequence) or isinstance(
            raw_items,
            (str, bytes, bytearray),
        ):
            raise MCPProviderError("perception MCP result must contain an items sequence")
        provider, model, metadata = _provider_fields(
            payload,
            default_provider=self.provider,
            default_model=self.model,
        )
        return PerceptionResult(
            items=tuple(raw_items),
            provider=provider,
            model=model,
            metadata=metadata,
        )


__all__ = [
    "MCPPerceptionProvider",
    "MCPProviderError",
    "MCPToolClient",
    "MCPVLAProvider",
]
