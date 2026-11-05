"""Compatibility import.

Canonical owner: ``alphaapollo.tool_execution.environments.alfworld.projection``.
"""

import sys
from importlib import import_module

_owner = import_module("alphaapollo.tool_execution.environments.alfworld.projection")
sys.modules[__name__] = _owner
