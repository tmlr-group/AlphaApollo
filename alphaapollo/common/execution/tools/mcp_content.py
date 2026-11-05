"""Compatibility import.

Canonical owner: ``alphaapollo.tool_execution.tools.mcp_content``.
"""

import sys
from importlib import import_module

_owner = import_module("alphaapollo.tool_execution.tools.mcp_content")
sys.modules[__name__] = _owner
