"""Compatibility import.

Canonical owner: ``alphaapollo.domains.bio.tools.hpa_context``.
"""

import sys
from importlib import import_module

_owner = import_module("alphaapollo.domains.bio.tools.hpa_context")
sys.modules[__name__] = _owner
