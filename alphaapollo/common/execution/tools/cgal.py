"""Compatibility import.

Canonical owner: ``alphaapollo.domains.math.tools.cgal``.
"""

import sys
from importlib import import_module

_owner = import_module("alphaapollo.domains.math.tools.cgal")
sys.modules[__name__] = _owner
