"""Compatibility import.

Canonical owner: ``alphaapollo.reasoning.agents.model.backends.codex_subscription``.
"""

import sys
from importlib import import_module

_owner = import_module("alphaapollo.reasoning.agents.model.backends.codex_subscription")
sys.modules[__name__] = _owner
