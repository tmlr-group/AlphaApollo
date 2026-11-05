"""Compatibility import.

Canonical owner: ``alphaapollo.tool_execution.sandbox.base``.
"""

import sys
from importlib import import_module

_owner = import_module("alphaapollo.tool_execution.sandbox.base")
sys.modules[__name__] = _owner
