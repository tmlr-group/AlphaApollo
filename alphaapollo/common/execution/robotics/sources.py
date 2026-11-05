"""Compatibility import.

Canonical owner: ``alphaapollo.domains.robotics.runtime.sources``.
"""

import sys
from importlib import import_module

_owner = import_module("alphaapollo.domains.robotics.runtime.sources")
sys.modules[__name__] = _owner
