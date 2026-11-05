"""Compatibility import.

Canonical owner: ``alphaapollo.tool_execution.process_group``.
"""

import sys
from importlib import import_module

_owner = import_module("alphaapollo.tool_execution.process_group")
sys.modules[__name__] = _owner
