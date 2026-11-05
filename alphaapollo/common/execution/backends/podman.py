"""Compatibility import.

Canonical owner: ``alphaapollo.tool_execution.backends.podman``.
"""

import sys
from importlib import import_module

_owner = import_module("alphaapollo.tool_execution.backends.podman")
sys.modules[__name__] = _owner
