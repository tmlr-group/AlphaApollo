"""Compatibility import.

Canonical owner: ``alphaapollo.domains.bio.runtime.strategy_evaluation``.
"""

import sys
from importlib import import_module

_owner = import_module("alphaapollo.domains.bio.runtime.strategy_evaluation")
sys.modules[__name__] = _owner
