"""Compatibility import.

Canonical owner: ``alphaapollo.tool_execution.sandbox.local``.
"""

import sys
from importlib import import_module

_owner = import_module("alphaapollo.tool_execution.sandbox.local")
sys.modules[__name__] = _owner
