# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"Immutable tool registry and argument validation."

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from alphaapollo.common.execution.tools.base import (
    ToolError,
    ToolRequest,
    ToolSpec,
    list_tool_specs,
)


@dataclass(frozen=True, slots=True, init=False)
class ToolCatalog:
    """Immutable catalog containing public tools and internal compatibility entries."""

    _specs: Mapping[str, ToolSpec]

    def __init__(self, specs: Iterable[ToolSpec] | None = None) -> None:
        selected = tuple(specs) if specs is not None else list_tool_specs(include_internal=True)
        by_id: dict[str, ToolSpec] = {}
        for spec in selected:
            if spec.tool_id in by_id:
                raise ValueError(f"duplicate tool id: {spec.tool_id}")
            by_id[spec.tool_id] = spec
        object.__setattr__(self, "_specs", MappingProxyType(by_id))

    def resolve(self, request: ToolRequest) -> ToolSpec | ToolError:
        """Resolve and validate one request without acquiring an execution backend."""
        spec = self._specs.get(request.tool_id)
        if spec is None:
            return _catalog_error(
                request,
                "unknown_tool",
                f"unknown tool: {request.tool_id}",
            )
        problem = _validate_value(request.arguments, spec.parameters, path="$.arguments")
        if problem is not None:
            return _catalog_error(request, "invalid_arguments", problem)
        return spec

    def get(self, tool_id: str) -> ToolSpec:
        """Return one registered spec or raise a stable lookup error."""
        try:
            return self._specs[tool_id]
        except KeyError as exc:
            raise KeyError(f"unknown tool id: {tool_id}") from exc

    def list_specs(self, *, include_internal: bool = False) -> tuple[ToolSpec, ...]:
        """List specs in registration order, hiding internal entries by default."""
        return tuple(
            spec for spec in self._specs.values() if include_internal or spec.model_visible
        )


def _validate_value(value: Any, schema: Mapping[str, Any], *, path: str) -> str | None:
    expected = schema.get("type")
    if expected == "object":
        if not isinstance(value, dict):
            return f"{path} must be an object"
        properties = schema.get("properties", {})
        required = schema.get("required", ())
        if not isinstance(properties, Mapping):
            return f"{path} has an invalid object schema"
        if isinstance(required, (str, bytes)) or not isinstance(required, (list, tuple)):
            return f"{path} has an invalid required-fields schema"
        for name in required:
            if not isinstance(name, str):
                return f"{path} has an invalid required field name"
            if name not in value:
                return f"{path}.{name} is required"
        for name, item in value.items():
            item_schema = properties.get(name)
            if item_schema is None:
                if schema.get("additionalProperties") is False:
                    return f"{path}.{name} is not allowed"
                continue
            problem = _validate_value(item, item_schema, path=f"{path}.{name}")
            if problem is not None:
                return problem
        return None
    if expected == "array":
        if not isinstance(value, list):
            return f"{path} must be an array"
        minimum = schema.get("minItems")
        if isinstance(minimum, int) and not isinstance(minimum, bool) and len(value) < minimum:
            return f"{path} must contain at least {minimum} item(s)"
        maximum = schema.get("maxItems")
        if isinstance(maximum, int) and not isinstance(maximum, bool) and len(value) > maximum:
            return f"{path} must contain at most {maximum} item(s)"
        item_schema = schema.get("items")
        if isinstance(item_schema, Mapping):
            for index, item in enumerate(value):
                problem = _validate_value(item, item_schema, path=f"{path}[{index}]")
                if problem is not None:
                    return problem
        return None
    if expected == "string":
        if not isinstance(value, str):
            return f"{path} must be a string"
        allowed = schema.get("enum")
        if isinstance(allowed, (list, tuple)) and value not in allowed:
            return f"{path} must be one of {list(allowed)!r}"
        return None
    if expected == "number":
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
        ):
            return f"{path} must be a finite number"
        minimum = schema.get("minimum")
        if isinstance(minimum, (int, float)) and not isinstance(minimum, bool) and value < minimum:
            return f"{path} must be greater than or equal to {minimum}"
        maximum = schema.get("maximum")
        if isinstance(maximum, (int, float)) and not isinstance(maximum, bool) and value > maximum:
            return f"{path} must be less than or equal to {maximum}"
        return None
    if expected == "integer":
        if isinstance(value, bool) or not isinstance(value, int):
            return f"{path} must be an integer"
        minimum = schema.get("minimum")
        if isinstance(minimum, (int, float)) and not isinstance(minimum, bool) and value < minimum:
            return f"{path} must be greater than or equal to {minimum}"
        maximum = schema.get("maximum")
        if isinstance(maximum, (int, float)) and not isinstance(maximum, bool) and value > maximum:
            return f"{path} must be less than or equal to {maximum}"
        return None
    if expected == "boolean":
        return None if isinstance(value, bool) else f"{path} must be a boolean"
    return f"{path} uses unsupported schema type {expected!r}"


def _catalog_error(request: ToolRequest, code: str, message: str) -> ToolError:
    return ToolError(
        stage="catalog",
        code=code,
        message=message,
        call_id=request.call_id,
        tool_id=request.tool_id,
    )
