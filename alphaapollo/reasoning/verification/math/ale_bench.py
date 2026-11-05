"""Compatibility import.

Canonical owner: ``alphaapollo.domains.math.verification.ale_bench``.
"""

import sys
from importlib import import_module

_owner = import_module("alphaapollo.domains.math.verification.ale_bench")
sys.modules[__name__] = _owner
