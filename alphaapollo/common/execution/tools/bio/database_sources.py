"""Compatibility import.

Canonical owner: ``alphaapollo.domains.bio.tools.database_sources``.
"""

import sys
from importlib import import_module

_owner = import_module("alphaapollo.domains.bio.tools.database_sources")
sys.modules[__name__] = _owner
