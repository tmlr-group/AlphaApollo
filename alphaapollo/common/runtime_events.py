"""Compatibility import.

Canonical owner: ``alphaapollo.records.runtime_events``.
"""

import sys
from importlib import import_module

_owner = import_module("alphaapollo.records.runtime_events")
sys.modules[__name__] = _owner
