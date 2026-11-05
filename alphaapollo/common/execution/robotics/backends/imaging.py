"""Compatibility import.

Canonical owner: ``alphaapollo.domains.robotics.runtime.backends.imaging``.
"""

import sys
from importlib import import_module

_owner = import_module("alphaapollo.domains.robotics.runtime.backends.imaging")
sys.modules[__name__] = _owner
