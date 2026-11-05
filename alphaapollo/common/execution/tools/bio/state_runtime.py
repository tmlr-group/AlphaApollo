"""Compatibility import.

Canonical owner: ``alphaapollo.domains.bio.tools.state_runtime``.
"""

import sys
from importlib import import_module

_owner = import_module("alphaapollo.domains.bio.tools.state_runtime")
sys.modules[__name__] = _owner
