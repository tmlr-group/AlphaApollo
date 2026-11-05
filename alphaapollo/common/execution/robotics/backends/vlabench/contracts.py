"""Compatibility import.

Canonical owner: ``alphaapollo.domains.robotics.runtime.backends.vlabench.contracts``.
"""

import sys
from importlib import import_module

_owner = import_module("alphaapollo.domains.robotics.runtime.backends.vlabench.contracts")
sys.modules[__name__] = _owner
