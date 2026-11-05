"""Compatibility import.

Canonical owner: ``alphaapollo.tool_execution.backends.manager``.
"""

import sys
from importlib import import_module

_owner = import_module("alphaapollo.tool_execution.backends.manager")
sys.modules[__name__] = _owner
