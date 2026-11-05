"""Compatibility import.

Canonical owner: ``alphaapollo.tool_execution.tools.readonly``.
"""

import sys
from importlib import import_module

_owner = import_module("alphaapollo.tool_execution.tools.readonly")
sys.modules[__name__] = _owner
