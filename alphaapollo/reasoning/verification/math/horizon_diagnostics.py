"""Compatibility import.

Canonical owner: ``alphaapollo.domains.math.verification.horizon_diagnostics``.
"""

import sys
from importlib import import_module

_owner = import_module("alphaapollo.domains.math.verification.horizon_diagnostics")
sys.modules[__name__] = _owner
