"""Compatibility import.

Canonical owner: ``alphaapollo.domains.math.circle_packing.environment``.
"""

import sys
from importlib import import_module

_owner = import_module("alphaapollo.domains.math.circle_packing.environment")
sys.modules[__name__] = _owner
