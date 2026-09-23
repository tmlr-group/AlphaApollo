"""Typed tool contracts, registry, and built-in implementations."""

from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTS = {
    "CGAL_SURFACE_REMESH_SPEC": "alphaapollo.common.execution.tools.cgal",
    "CGAL_SURFACE_REMESH_TOOL_ID": "alphaapollo.common.execution.tools.cgal",
    "INTERNAL_PYTHON_TOOL_ID": "alphaapollo.common.execution.tools.base",
    "PI_SOURCE": "alphaapollo.common.execution.tools.base",
    "PI_SOURCE_COMMIT": "alphaapollo.common.execution.tools.base",
    "PUBLIC_TOOL_IDS": "alphaapollo.common.execution.tools.base",
    "BashTool": "alphaapollo.common.execution.tools.builtins.shell",
    "CostProgressRecord": "alphaapollo.common.execution.tools.schemas",
    "CgalSurfaceRemeshTool": "alphaapollo.common.execution.tools.cgal",
    "EditTool": "alphaapollo.common.execution.tools.builtins.files",
    "ExecutionContext": "alphaapollo.common.execution.tools.base",
    "ExecutionPolicy": "alphaapollo.common.execution.tools.gateway",
    "FindTool": "alphaapollo.common.execution.tools.builtins.files",
    "GrepTool": "alphaapollo.common.execution.tools.builtins.files",
    "LsTool": "alphaapollo.common.execution.tools.builtins.files",
    "MATH_TOOL_IDS": "alphaapollo.common.execution.tools.math",
    "MATH_TOOL_DESCRIPTORS": "alphaapollo.common.execution.tools.math",
    "MATH_TOOL_SPECS": "alphaapollo.common.execution.tools.math",
    "MATH_TOOL_PRESET_IDS": "alphaapollo.common.execution.tools.math",
    "MATH_TOOL_PRESETS": "alphaapollo.common.execution.tools.math",
    "MathToolDescriptor": "alphaapollo.common.execution.tools.math",
    "MATLAB_EXECUTE_SPEC": "alphaapollo.common.execution.tools.matlab",
    "MATLAB_EXECUTE_TOOL_ID": "alphaapollo.common.execution.tools.matlab",
    "MatlabExecuteTool": "alphaapollo.common.execution.tools.matlab",
    "SAGE_EXECUTE_SPEC": "alphaapollo.common.execution.tools.sage",
    "SAGE_EXECUTE_TOOL_ID": "alphaapollo.common.execution.tools.sage",
    "SageExecuteTool": "alphaapollo.common.execution.tools.sage",
    "PythonCompatibilityTool": "alphaapollo.common.execution.tools.builtins.shell",
    "PYTHON_EXECUTE_SPEC": "alphaapollo.common.execution.tools.math",
    "PYTHON_EXECUTE_TOOL_ID": "alphaapollo.common.execution.tools.math",
    "PythonExecuteTool": "alphaapollo.common.execution.tools.math",
    "PythonTool": "alphaapollo.common.execution.tools.builtins.shell",
    "ReadTool": "alphaapollo.common.execution.tools.builtins.files",
    "ToolCallRecord": "alphaapollo.common.execution.tools.schemas",
    "ToolCatalog": "alphaapollo.common.execution.tools.registry",
    "ToolError": "alphaapollo.common.execution.tools.base",
    "ToolExecutor": "alphaapollo.common.execution.tools.base",
    "ToolRequest": "alphaapollo.common.execution.tools.base",
    "ToolResponse": "alphaapollo.common.execution.tools.base",
    "ToolSpec": "alphaapollo.common.execution.tools.base",
    "WorkspaceTool": "alphaapollo.common.execution.tools.builtins.files",
    "WriteTool": "alphaapollo.common.execution.tools.builtins.files",
    "build_python_command": "alphaapollo.common.execution.tools.builtins.shell",
    "build_workspace_command": "alphaapollo.common.execution.tools.builtins.files",
    "export_openai_tools": "alphaapollo.common.execution.tools.base",
    "expand_math_tool_ids": "alphaapollo.common.execution.tools.math",
    "get_math_tool_descriptor": "alphaapollo.common.execution.tools.math",
    "get_tool_spec": "alphaapollo.common.execution.tools.base",
    "get_math_tool_spec": "alphaapollo.common.execution.tools.math",
    "list_tool_specs": "alphaapollo.common.execution.tools.base",
    "list_math_tool_specs": "alphaapollo.common.execution.tools.math",
    "math_bridge_environment_names": "alphaapollo.common.execution.tools.math",
    "math_bridge_limits": "alphaapollo.common.execution.tools.math",
    "math_tool_failure_guidance": "alphaapollo.common.execution.tools.math",
    "wrap_v2_python_code": "alphaapollo.common.execution.tools.builtins.shell",
}


def __getattr__(name: str) -> Any:
    module_name = _EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module_name), name)
    globals()[name] = value
    return value


__all__ = list(_EXPORTS)
