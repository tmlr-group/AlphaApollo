"""Compatibility alias for :mod:`alphaapollo.reasoning.agents.external.agents.codex`."""

import sys as _sys
from importlib import import_module as _import_module

_owner = _import_module("alphaapollo.reasoning.agents.external.agents.codex")

_sys.modules[__name__] = _owner
