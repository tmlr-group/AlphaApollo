"""Compatibility import.

Canonical owner: ``alphaapollo.domains.robotics.runtime.backends.robodojo.capture``.
"""

import sys
from importlib import import_module

_owner = import_module("alphaapollo.domains.robotics.runtime.backends.robodojo.capture")
sys.modules[__name__] = _owner
