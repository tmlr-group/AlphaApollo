"""Compatibility import.

Canonical owner: ``alphaapollo.domains.robotics.environment.projection``.
"""

import sys
from importlib import import_module

_owner = import_module("alphaapollo.domains.robotics.environment.projection")
sys.modules[__name__] = _owner
