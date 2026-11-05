"""Compatibility import.

Canonical owner: ``alphaapollo.integrations.diana.grading.math.integer``.
"""

import sys
from importlib import import_module

_owner = import_module("alphaapollo.integrations.diana.grading.math.integer")
sys.modules[__name__] = _owner
