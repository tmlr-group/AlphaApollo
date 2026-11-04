"""Compatibility alias for :mod:`alphaapollo.task_service.setup_transition`."""

import sys as _sys
from importlib import import_module as _import_module

_owner = _import_module("alphaapollo.task_service.setup_transition")

_sys.modules[__name__] = _owner
