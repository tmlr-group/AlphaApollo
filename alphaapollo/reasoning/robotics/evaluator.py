"""Compatibility import.

Canonical owner: ``alphaapollo.domains.robotics.planning.evaluator``.
"""

import sys
from importlib import import_module

_owner = import_module("alphaapollo.domains.robotics.planning.evaluator")
sys.modules[__name__] = _owner
