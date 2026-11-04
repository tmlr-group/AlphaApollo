"""Compatibility alias for :mod:`alphaapollo.reasoning.agents.alphaapollo_agent_runtime`."""

import sys as _sys
from importlib import import_module as _import_module

_owner = _import_module("alphaapollo.reasoning.agents.alphaapollo_agent_runtime")

_sys.modules[__name__] = _owner
