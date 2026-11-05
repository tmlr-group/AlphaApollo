"""Compatibility import.

Canonical owner: ``alphaapollo.domains.robotics.planning.interaction``.
"""

import sys
from importlib import import_module

_owner = import_module("alphaapollo.domains.robotics.planning.interaction")
sys.modules[__name__] = _owner
