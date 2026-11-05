"""Compatibility import.

Canonical owner: ``alphaapollo.tool_execution.tools.builtins.files``.
"""

import sys
from importlib import import_module

_owner = import_module("alphaapollo.tool_execution.tools.builtins.files")
sys.modules[__name__] = _owner
