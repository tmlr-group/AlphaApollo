"""Compatibility import.

Canonical owner: ``alphaapollo.domains.robotics.tools.vla``.
"""

import sys
from importlib import import_module

_owner = import_module("alphaapollo.domains.robotics.tools.vla")
sys.modules[__name__] = _owner
