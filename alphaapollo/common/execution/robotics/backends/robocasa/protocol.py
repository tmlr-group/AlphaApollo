"""Compatibility import.

Canonical owner: ``alphaapollo.domains.robotics.runtime.backends.robocasa.protocol``.
"""

import sys
from importlib import import_module

_owner = import_module("alphaapollo.domains.robotics.runtime.backends.robocasa.protocol")
sys.modules[__name__] = _owner
