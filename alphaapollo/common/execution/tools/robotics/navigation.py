"""Compatibility import.

Canonical owner: ``alphaapollo.domains.robotics.tools.navigation``.
"""

import sys
from importlib import import_module

_owner = import_module("alphaapollo.domains.robotics.tools.navigation")
sys.modules[__name__] = _owner
