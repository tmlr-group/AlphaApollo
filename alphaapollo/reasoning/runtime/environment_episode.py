"""Compatibility alias for :mod:`alphaapollo.reasoning.agents.environment_episode`."""

import sys as _sys
from importlib import import_module as _import_module

_owner = _import_module("alphaapollo.reasoning.agents.environment_episode")

_sys.modules[__name__] = _owner
