"""Compatibility import.

Canonical owner: ``alphaapollo.domains.math.tools.catalog``.
"""

import sys
from importlib import import_module

_owner = import_module("alphaapollo.domains.math.tools.catalog")
sys.modules[__name__] = _owner
