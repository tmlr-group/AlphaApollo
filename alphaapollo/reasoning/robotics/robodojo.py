"""Compatibility import.

Canonical owner: ``alphaapollo.domains.robotics.planning.robodojo``.
"""

import sys
from importlib import import_module

_owner = import_module("alphaapollo.domains.robotics.planning.robodojo")
sys.modules[__name__] = _owner
