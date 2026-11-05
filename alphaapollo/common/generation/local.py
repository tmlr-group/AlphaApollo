"""Compatibility import.

Canonical owner: ``alphaapollo.reasoning.agents.model.local``.
"""

import sys
from importlib import import_module

_owner = import_module("alphaapollo.reasoning.agents.model.local")
sys.modules[__name__] = _owner
