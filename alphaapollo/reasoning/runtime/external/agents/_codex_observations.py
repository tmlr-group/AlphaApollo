"""Compatibility entry for the canonical agents implementation.

Canonical module: alphaapollo.reasoning.agents.external.agents._codex_observations
"""

import sys as _sys
from importlib import import_module as _import_module

_owner = _import_module("alphaapollo.reasoning.agents.external.agents._codex_observations")

_sys.modules[__name__] = _owner
