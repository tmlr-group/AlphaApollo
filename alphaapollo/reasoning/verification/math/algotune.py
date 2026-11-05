"""Compatibility import.

Canonical owner: ``alphaapollo.domains.math.verification.algotune``.
"""

import sys
from importlib import import_module

_owner = import_module("alphaapollo.domains.math.verification.algotune")
sys.modules[__name__] = _owner
