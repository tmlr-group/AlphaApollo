"""Compatibility import.

Canonical owner: ``alphaapollo.tool_execution.tools.registry``.
"""

import sys
from importlib import import_module

_owner = import_module("alphaapollo.tool_execution.tools.registry")
sys.modules[__name__] = _owner
