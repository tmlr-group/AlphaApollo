"""Compatibility import.

Canonical owner: ``alphaapollo.reasoning.agents.model.base``.
"""

import sys
from importlib import import_module

_owner = import_module("alphaapollo.reasoning.agents.model.base")
sys.modules[__name__] = _owner
