"""Compatibility import.

Canonical owner: ``alphaapollo.domains.bio.environment.environment``.
"""

import sys
from importlib import import_module

_owner = import_module("alphaapollo.domains.bio.environment.environment")
sys.modules[__name__] = _owner
