"""Compatibility import.

Canonical owner: ``alphaapollo.reasoning.verification.answers.declared``.
"""

import sys
from importlib import import_module

_owner = import_module("alphaapollo.reasoning.verification.answers.declared")
sys.modules[__name__] = _owner
