"""Compatibility import.

Canonical owner: ``alphaapollo.domains.robotics.tools.executor``.
"""

import sys
from importlib import import_module

_owner = import_module("alphaapollo.domains.robotics.tools.executor")
sys.modules[__name__] = _owner
