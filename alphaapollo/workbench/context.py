"""Compatibility alias for :mod:`alphaapollo.task_service.conversation_context`."""

import sys as _sys
from importlib import import_module as _import_module

_owner = _import_module("alphaapollo.task_service.conversation_context")

_sys.modules[__name__] = _owner
