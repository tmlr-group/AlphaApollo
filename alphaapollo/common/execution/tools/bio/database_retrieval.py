"""Compatibility import.

Canonical owner: ``alphaapollo.domains.bio.tools.database_retrieval``.
"""

import sys
from importlib import import_module

_owner = import_module("alphaapollo.domains.bio.tools.database_retrieval")
sys.modules[__name__] = _owner
