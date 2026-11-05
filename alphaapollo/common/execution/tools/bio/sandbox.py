"""Compatibility import.

Canonical owner: ``alphaapollo.domains.bio.tools.sandbox``.
"""

import sys
from importlib import import_module

_owner = import_module("alphaapollo.domains.bio.tools.sandbox")
sys.modules[__name__] = _owner
