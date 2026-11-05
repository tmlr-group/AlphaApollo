"""Compatibility import.

Canonical owner: ``alphaapollo.records.artifacts.schemas``.
"""

import sys
from importlib import import_module

_owner = import_module("alphaapollo.records.artifacts.schemas")
sys.modules[__name__] = _owner
