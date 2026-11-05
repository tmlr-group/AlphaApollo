"""Compatibility import.

Canonical owner: ``alphaapollo.domains.bio.runtime.evolution``.
"""

import sys
from importlib import import_module

_owner = import_module("alphaapollo.domains.bio.runtime.evolution")
sys.modules[__name__] = _owner
