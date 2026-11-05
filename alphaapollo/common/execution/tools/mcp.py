"""Compatibility import.

Canonical owner: ``alphaapollo.tool_execution.tools.mcp``.
"""

import sys
from importlib import import_module

_owner = import_module("alphaapollo.tool_execution.tools.mcp")
sys.modules[__name__] = _owner
