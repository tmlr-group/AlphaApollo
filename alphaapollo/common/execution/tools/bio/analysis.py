"""Compatibility import.

Canonical owner: ``alphaapollo.domains.bio.tools.analysis``.
"""

import sys
from importlib import import_module

_owner = import_module("alphaapollo.domains.bio.tools.analysis")
sys.modules[__name__] = _owner
