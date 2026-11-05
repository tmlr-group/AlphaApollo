"""Typed tool contracts, registry, and built-in implementations."""

from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTS = {
    "CGAL_SURFACE_REMESH_SPEC": "alphaapollo.domains.math.tools.cgal",
    "CGAL_SURFACE_REMESH_TOOL_ID": "alphaapollo.domains.math.tools.cgal",
    "INTERNAL_PYTHON_TOOL_ID": "alphaapollo.tool_execution.tools.base",
    "PI_SOURCE": "alphaapollo.tool_execution.tools.base",
    "PI_SOURCE_COMMIT": "alphaapollo.tool_execution.tools.base",
    "PUBLIC_TOOL_IDS": "alphaapollo.tool_execution.tools.base",
    "BashTool": "alphaapollo.tool_execution.tools.builtins.shell",
    "CostProgressRecord": "alphaapollo.tool_execution.tools.schemas",
    "CgalSurfaceRemeshTool": "alphaapollo.domains.math.tools.cgal",
    "EditTool": "alphaapollo.tool_execution.tools.builtins.files",
    "ExecutionContext": "alphaapollo.tool_execution.tools.base",
    "ExecutionPolicy": "alphaapollo.tool_execution.tools.gateway",
    "FindTool": "alphaapollo.tool_execution.tools.builtins.files",
    "GrepTool": "alphaapollo.tool_execution.tools.builtins.files",
    "LsTool": "alphaapollo.tool_execution.tools.builtins.files",
    "MATH_TOOL_IDS": "alphaapollo.domains.math.tools",
    "MATH_TOOL_DESCRIPTORS": "alphaapollo.domains.math.tools",
    "MATH_TOOL_SPECS": "alphaapollo.domains.math.tools",
    "MATH_TOOL_PRESET_IDS": "alphaapollo.domains.math.tools",
    "MATH_TOOL_PRESETS": "alphaapollo.domains.math.tools",
    "MathToolDescriptor": "alphaapollo.domains.math.tools",
    "MATLAB_EXECUTE_SPEC": "alphaapollo.domains.math.tools.matlab",
    "MATLAB_EXECUTE_TOOL_ID": "alphaapollo.domains.math.tools.matlab",
    "MatlabExecuteTool": "alphaapollo.domains.math.tools.matlab",
    "SAGE_EXECUTE_SPEC": "alphaapollo.domains.math.tools.sage",
    "SAGE_EXECUTE_TOOL_ID": "alphaapollo.domains.math.tools.sage",
    "SageExecuteTool": "alphaapollo.domains.math.tools.sage",
    "PythonCompatibilityTool": "alphaapollo.tool_execution.tools.builtins.shell",
    "PYTHON_EXECUTE_SPEC": "alphaapollo.domains.math.tools",
    "PYTHON_EXECUTE_TOOL_ID": "alphaapollo.domains.math.tools",
    "PythonExecuteTool": "alphaapollo.domains.math.tools",
    "PythonTool": "alphaapollo.tool_execution.tools.builtins.shell",
    "ReadTool": "alphaapollo.tool_execution.tools.builtins.files",
    "ToolCallRecord": "alphaapollo.tool_execution.tools.schemas",
    "ToolCatalog": "alphaapollo.tool_execution.tools.registry",
    "ToolError": "alphaapollo.tool_execution.tools.base",
    "ToolExecutor": "alphaapollo.tool_execution.tools.base",
    "ToolRequest": "alphaapollo.tool_execution.tools.base",
    "ToolResponse": "alphaapollo.tool_execution.tools.base",
    "ToolSpec": "alphaapollo.tool_execution.tools.base",
    "WorkspaceTool": "alphaapollo.tool_execution.tools.builtins.files",
    "WriteTool": "alphaapollo.tool_execution.tools.builtins.files",
    "build_python_command": "alphaapollo.tool_execution.tools.builtins.shell",
    "build_workspace_command": "alphaapollo.tool_execution.tools.builtins.files",
    "export_openai_tools": "alphaapollo.tool_execution.tools.base",
    "expand_math_tool_ids": "alphaapollo.domains.math.tools",
    "get_math_tool_descriptor": "alphaapollo.domains.math.tools",
    "get_tool_spec": "alphaapollo.tool_execution.tools.base",
    "get_math_tool_spec": "alphaapollo.domains.math.tools",
    "list_tool_specs": "alphaapollo.tool_execution.tools.base",
    "list_math_tool_specs": "alphaapollo.domains.math.tools",
    "math_bridge_environment_names": "alphaapollo.domains.math.tools",
    "math_bridge_limits": "alphaapollo.domains.math.tools",
    "math_tool_failure_guidance": "alphaapollo.domains.math.tools",
    "wrap_v2_python_code": "alphaapollo.tool_execution.tools.builtins.shell",
}


def __getattr__(name: str) -> Any:
    module_name = _EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module_name), name)
    globals()[name] = value
    return value


__all__ = list(_EXPORTS)
