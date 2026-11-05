"""Compatibility import.

Canonical owner: ``alphaapollo.domains.robotics.planning.verification``.
"""

import sys
from importlib import import_module

_owner = import_module("alphaapollo.domains.robotics.planning.verification")
sys.modules[__name__] = _owner
