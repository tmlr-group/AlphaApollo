"""Compatibility import.

Canonical owner: ``alphaapollo.tool_execution.environments.appworld``.
"""

import sys
from importlib import import_module

_owner = import_module("alphaapollo.tool_execution.environments.appworld")
sys.modules[__name__] = _owner
