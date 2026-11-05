"""Compatibility import.

Canonical owner: ``alphaapollo.domains.bio.tools.evidence``.
"""

import sys
from importlib import import_module

_owner = import_module("alphaapollo.domains.bio.tools.evidence")
sys.modules[__name__] = _owner
