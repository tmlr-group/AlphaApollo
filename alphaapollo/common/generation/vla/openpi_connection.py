"""Compatibility import.

Canonical owner: ``alphaapollo.domains.robotics.policy.openpi_connection``.
"""

import sys
from importlib import import_module

_owner = import_module("alphaapollo.domains.robotics.policy.openpi_connection")
sys.modules[__name__] = _owner
