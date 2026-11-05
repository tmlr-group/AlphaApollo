"""Compatibility import.

Canonical owner: ``alphaapollo.domains.math.tools.matlab``.
"""

import sys
from importlib import import_module

_owner = import_module("alphaapollo.domains.math.tools.matlab")
sys.modules[__name__] = _owner
