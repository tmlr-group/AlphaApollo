"""Compatibility import.

Canonical owner: ``alphaapollo.integrations.diana.grading.math.symbolic``.
"""

import sys
from importlib import import_module

_owner = import_module("alphaapollo.integrations.diana.grading.math.symbolic")
sys.modules[__name__] = _owner
