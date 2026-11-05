"""Compatibility import.

Canonical owner: ``alphaapollo.domains.robotics.runtime.backends.robocasa.observation``.
"""

import sys
from importlib import import_module

_owner = import_module("alphaapollo.domains.robotics.runtime.backends.robocasa.observation")
sys.modules[__name__] = _owner
