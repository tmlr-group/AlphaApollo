"""Compatibility import.

Canonical owner: ``alphaapollo.domains.bio.tools.response_matrix``.
"""

import sys
from importlib import import_module

_owner = import_module("alphaapollo.domains.bio.tools.response_matrix")
sys.modules[__name__] = _owner
