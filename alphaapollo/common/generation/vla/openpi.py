"""Compatibility import.

Canonical owner: ``alphaapollo.domains.robotics.policy.openpi``.
"""

import sys
from importlib import import_module

_owner = import_module("alphaapollo.domains.robotics.policy.openpi")
sys.modules[__name__] = _owner
