"""Compatibility import.

Canonical owner: ``alphaapollo.reasoning.agents.model.backends.openai_compatible``.
"""

import sys
from importlib import import_module

_owner = import_module("alphaapollo.reasoning.agents.model.backends.openai_compatible")
sys.modules[__name__] = _owner
