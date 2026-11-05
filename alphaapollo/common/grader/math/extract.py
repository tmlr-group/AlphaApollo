"""Compatibility import.

Canonical owner: ``alphaapollo.domains.math.answers.extract``.
"""

import sys
from importlib import import_module

_owner = import_module("alphaapollo.domains.math.answers.extract")
sys.modules[__name__] = _owner
