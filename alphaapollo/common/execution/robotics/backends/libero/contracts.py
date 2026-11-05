"""Compatibility import.

Canonical owner: ``alphaapollo.domains.robotics.runtime.backends.libero.contracts``.
"""

import sys
from importlib import import_module

_owner = import_module("alphaapollo.domains.robotics.runtime.backends.libero.contracts")
sys.modules[__name__] = _owner
