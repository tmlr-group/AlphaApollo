"""Compatibility import.

Canonical owner: ``alphaapollo.domains.math.verification.lean4``.
"""

import sys
from importlib import import_module

_owner = import_module("alphaapollo.domains.math.verification.lean4")
sys.modules[__name__] = _owner
