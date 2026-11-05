"""Compatibility import.

Canonical owner: ``alphaapollo.domains.robotics.planning.profile``.
"""

import sys
from importlib import import_module

_owner = import_module("alphaapollo.domains.robotics.planning.profile")
sys.modules[__name__] = _owner
