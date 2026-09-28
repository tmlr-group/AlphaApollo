# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""One discovery catalog for AlphaApollo's professional Math tool surface."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType

from alphaapollo.common.execution.tools.base import ToolSpec
from alphaapollo.common.execution.tools.cgal import CGAL_SURFACE_REMESH_SPEC
from alphaapollo.common.execution.tools.math.python import PYTHON_EXECUTE_SPEC
from alphaapollo.common.execution.tools.math.regina import REGINA_TOOL_SPECS
from alphaapollo.common.execution.tools.matlab import MATLAB_EXECUTE_SPEC
from alphaapollo.common.execution.tools.registry import ToolCatalog
from alphaapollo.common.execution.tools.sage import SAGE_EXECUTE_SPEC

_EXECUTION_KINDS = frozenset(
    {
        "sandbox",
        "container",
        "persistent_engine",
        "host_subprocess",
    }
)
_MAX_FAILURE_GUIDANCE_CHARS = 512


@dataclass(frozen=True, slots=True)
class MathToolDescriptor:
    """ToolSpec plus the composition metadata needed before executor startup."""

    spec: ToolSpec
    execution_kind: str
    failure_guidance: str
    environment_variables: tuple[str, ...] = ()
    bridge_timeout_s: float | None = None
    bridge_max_tool_calls: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.spec, ToolSpec):
            raise TypeError("MathToolDescriptor.spec must be a ToolSpec")
        if self.execution_kind not in _EXECUTION_KINDS:
            raise ValueError(f"execution_kind must be one of {sorted(_EXECUTION_KINDS)}")
        if not isinstance(self.failure_guidance, str) or not self.failure_guidance.strip():
            raise ValueError("failure_guidance must be a non-empty string")
        if len(self.failure_guidance) > _MAX_FAILURE_GUIDANCE_CHARS:
            raise ValueError(
                f"failure_guidance must be at most {_MAX_FAILURE_GUIDANCE_CHARS} characters"
            )
        if any(
            not isinstance(name, str) or not name.strip() for name in self.environment_variables
        ):
            raise ValueError("environment_variables must contain non-empty names")
        if self.bridge_timeout_s is not None and (
            isinstance(self.bridge_timeout_s, bool)
            or not isinstance(self.bridge_timeout_s, (int, float))
            or not math.isfinite(self.bridge_timeout_s)
            or self.bridge_timeout_s <= 0
        ):
            raise ValueError("bridge_timeout_s must be finite and positive")
        if self.bridge_max_tool_calls is not None and (
            isinstance(self.bridge_max_tool_calls, bool)
            or not isinstance(self.bridge_max_tool_calls, int)
            or self.bridge_max_tool_calls < 1
        ):
            raise ValueError("bridge_max_tool_calls must be positive")


# Descriptors are the one ordered authority: generic computation first, then
# external engines, then Regina's state inspection and mutation pair. Public
# specs and ids below are projections, not parallel registries.
MATH_TOOL_DESCRIPTORS: Mapping[str, MathToolDescriptor] = MappingProxyType(
    {
        PYTHON_EXECUTE_SPEC.tool_id: MathToolDescriptor(
            PYTHON_EXECUTE_SPEC,
            "sandbox",
            (
                "Check that code is non-empty and timeout is positive. If the sandbox is "
                "unavailable, verify rootless Podman and the configured Python image; retry "
                "only after correcting the reported stderr or error code."
            ),
        ),
        CGAL_SURFACE_REMESH_SPEC.tool_id: MathToolDescriptor(
            CGAL_SURFACE_REMESH_SPEC,
            "container",
            (
                "Use an existing workspace-relative .ply/.off input and a fresh output path. "
                "If execution cannot start, build the pinned CGAL image and verify rootless "
                "Podman; treat preview metrics as diagnostic, not acceptance."
            ),
            bridge_timeout_s=600.0,
            bridge_max_tool_calls=4,
        ),
        MATLAB_EXECUTE_SPEC.tool_id: MathToolDescriptor(
            MATLAB_EXECUTE_SPEC,
            "persistent_engine",
            (
                "Check MATLAB syntax and a positive timeout. Startup/license failures require "
                "a licensed MATLAB installation plus the matching Engine for Python; keep "
                "task files in the external Agent workspace."
            ),
            environment_variables=(
                "LD_LIBRARY_PATH",
                "LM_LICENSE_FILE",
                "MATLABROOT",
                "MLM_LICENSE_FILE",
                "PYTHONPATH",
            ),
        ),
        SAGE_EXECUTE_SPEC.tool_id: MathToolDescriptor(
            SAGE_EXECUTE_SPEC,
            "host_subprocess",
            (
                "Check SageMath syntax and a positive timeout. For an unavailable executable, "
                "install SageMath or set ALPHAAPOLLO_SAGE_COMMAND; keep task files in the "
                "external Agent workspace."
            ),
            environment_variables=("ALPHAAPOLLO_SAGE_COMMAND",),
        ),
        REGINA_TOOL_SPECS[0].tool_id: MathToolDescriptor(
            REGINA_TOOL_SPECS[0],
            "host_subprocess",
            (
                "Pass the complete state and matching digest from the task or previous result. "
                "If Regina is unavailable, install the math-regina extra; inspect does not "
                "accept or simplify a candidate."
            ),
        ),
        REGINA_TOOL_SPECS[1].tool_id: MathToolDescriptor(
            REGINA_TOOL_SPECS[1],
            "host_subprocess",
            (
                "Enumerate first, then apply an exact returned locator with the complete "
                "state/digest. Do not invent indices; if Regina is unavailable, install the "
                "math-regina extra, and leave acceptance to the trusted Verifier."
            ),
        ),
    }
)
MATH_TOOL_SPECS: tuple[ToolSpec, ...] = tuple(
    descriptor.spec for descriptor in MATH_TOOL_DESCRIPTORS.values()
)
MATH_TOOL_IDS = tuple(MATH_TOOL_DESCRIPTORS)

MATH_TOOL_PRESETS: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        "preset-math-all": MATH_TOOL_IDS,
        "preset-math-compute": (
            PYTHON_EXECUTE_SPEC.tool_id,
            MATLAB_EXECUTE_SPEC.tool_id,
            SAGE_EXECUTE_SPEC.tool_id,
        ),
        "preset-math-geometry": (CGAL_SURFACE_REMESH_SPEC.tool_id,),
        "preset-math-topology": tuple(spec.tool_id for spec in REGINA_TOOL_SPECS),
    }
)
MATH_TOOL_PRESET_IDS = tuple(MATH_TOOL_PRESETS)

_MATH_TOOL_CATALOG = ToolCatalog(MATH_TOOL_SPECS)


def get_math_tool_spec(tool_id: str) -> ToolSpec:
    """Return one canonical Math ToolSpec by its public Agent-visible id."""

    return _MATH_TOOL_CATALOG.get(tool_id)


def list_math_tool_specs() -> tuple[ToolSpec, ...]:
    """Return the complete model-visible Math tool surface in stable order."""

    return _MATH_TOOL_CATALOG.list_specs()


def get_math_tool_descriptor(tool_id: str) -> MathToolDescriptor:
    """Return composition metadata for one public Math tool."""

    try:
        return MATH_TOOL_DESCRIPTORS[tool_id]
    except KeyError as exc:
        raise KeyError(f"unknown Math tool id: {tool_id}") from exc


def expand_math_tool_ids(tool_ids: Sequence[str]) -> tuple[str, ...]:
    """Expand YAML-friendly Math preset names into a stable explicit allowlist."""

    if isinstance(tool_ids, (str, bytes)) or not isinstance(tool_ids, Sequence):
        raise TypeError("tool_ids must be a sequence of tool or preset names")
    expanded: list[str] = []
    for tool_id in tool_ids:
        if not isinstance(tool_id, str) or not tool_id.strip():
            raise ValueError("tool and preset names must be non-empty strings")
        if tool_id.startswith("preset-math-"):
            try:
                selected = MATH_TOOL_PRESETS[tool_id]
            except KeyError as exc:
                raise KeyError(
                    f"unknown Math tool preset {tool_id!r}; available presets: "
                    f"{list(MATH_TOOL_PRESET_IDS)!r}"
                ) from exc
        else:
            selected = (tool_id,)
        for selected_id in selected:
            if selected_id not in expanded:
                expanded.append(selected_id)
    return tuple(expanded)


def math_tool_failure_guidance(tool_ids: Sequence[str]) -> Mapping[str, str]:
    """Return deterministic Agent recovery guidance for selected Math tools."""

    expanded = expand_math_tool_ids(tool_ids)
    return MappingProxyType(
        {
            tool_id: get_math_tool_descriptor(tool_id).failure_guidance
            for tool_id in expanded
            if tool_id in MATH_TOOL_DESCRIPTORS
        }
    )


def math_bridge_limits(tool_ids: Sequence[str]) -> tuple[float | None, int | None]:
    """Combine selected per-tool bridge limits conservatively."""

    selected = [
        get_math_tool_descriptor(name)
        for name in expand_math_tool_ids(tool_ids)
        if name in MATH_TOOL_DESCRIPTORS
    ]
    timeouts = [item.bridge_timeout_s for item in selected if item.bridge_timeout_s is not None]
    budgets = [
        item.bridge_max_tool_calls for item in selected if item.bridge_max_tool_calls is not None
    ]
    return (min(timeouts, default=None), min(budgets, default=None))


def math_bridge_environment_names(tool_ids: Sequence[str]) -> tuple[str, ...]:
    """Return the ordered union of deployment variables needed by selected tools."""

    names = {
        name
        for tool_id in expand_math_tool_ids(tool_ids)
        if tool_id in MATH_TOOL_DESCRIPTORS
        for name in get_math_tool_descriptor(tool_id).environment_variables
    }
    return tuple(sorted(names))


__all__ = [
    "MATH_TOOL_IDS",
    "MATH_TOOL_DESCRIPTORS",
    "MATH_TOOL_PRESET_IDS",
    "MATH_TOOL_PRESETS",
    "MATH_TOOL_SPECS",
    "MathToolDescriptor",
    "expand_math_tool_ids",
    "get_math_tool_descriptor",
    "get_math_tool_spec",
    "math_bridge_environment_names",
    "math_bridge_limits",
    "math_tool_failure_guidance",
    "list_math_tool_specs",
]
