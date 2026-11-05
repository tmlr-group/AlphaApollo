"""Compatibility alias for :mod:`alphaapollo.reasoning.agents.observation_history`."""

import sys as _sys
from importlib import import_module as _import_module

_owner = _import_module("alphaapollo.reasoning.agents.observation_history")

_sys.modules[__name__] = _owner
