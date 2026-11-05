"""Compatibility import.

Canonical owner: ``alphaapollo.domains.math.verification.native``.
"""

import sys
from importlib import import_module

_owner = import_module("alphaapollo.domains.math.verification.native")
sys.modules[__name__] = _owner
