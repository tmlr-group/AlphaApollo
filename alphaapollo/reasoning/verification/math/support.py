"""Compatibility import.

Canonical owner: ``alphaapollo.domains.math.verification.support``.
"""

import sys
from importlib import import_module

_owner = import_module("alphaapollo.domains.math.verification.support")
sys.modules[__name__] = _owner
