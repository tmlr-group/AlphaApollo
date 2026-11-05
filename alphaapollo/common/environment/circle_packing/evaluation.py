"""Compatibility import.

Canonical owner: ``alphaapollo.domains.math.circle_packing.evaluation``.
"""

import sys
from importlib import import_module

_owner = import_module("alphaapollo.domains.math.circle_packing.evaluation")
sys.modules[__name__] = _owner
