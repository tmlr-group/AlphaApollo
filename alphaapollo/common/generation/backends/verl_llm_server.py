"""Compatibility import.

Canonical owner: ``alphaapollo.reasoning.agents.model.backends.verl_llm_server``.
"""

import sys
from importlib import import_module

_owner = import_module("alphaapollo.reasoning.agents.model.backends.verl_llm_server")
sys.modules[__name__] = _owner
