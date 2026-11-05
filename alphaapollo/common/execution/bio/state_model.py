"""Compatibility import.

Canonical owner: ``alphaapollo.domains.bio.runtime.state_model``.
"""

import sys
from importlib import import_module

_owner = import_module("alphaapollo.domains.bio.runtime.state_model")
sys.modules[__name__] = _owner
