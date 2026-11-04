"""Compatibility alias for :mod:`alphaapollo.records.trajectory._recorder.contracts`."""

import sys as _sys
from importlib import import_module as _import_module

_sys.modules[__name__] = _import_module("alphaapollo.records.trajectory._recorder.contracts")
