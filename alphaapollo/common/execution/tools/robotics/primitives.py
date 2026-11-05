"""Compatibility import.

Canonical owner: ``alphaapollo.domains.robotics.tools.primitives``.
"""

import sys
from importlib import import_module

_owner = import_module("alphaapollo.domains.robotics.tools.primitives")
sys.modules[__name__] = _owner
