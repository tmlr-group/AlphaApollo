"""Compatibility import.

Canonical owner: ``alphaapollo.domains.robotics.runtime.backends.libero.control``.
"""

import sys
from importlib import import_module

_owner = import_module("alphaapollo.domains.robotics.runtime.backends.libero.control")
sys.modules[__name__] = _owner
