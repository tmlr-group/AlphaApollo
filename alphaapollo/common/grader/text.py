"""Compatibility import.

Canonical owner: ``alphaapollo.reasoning.verification.answers.text``.
"""

import sys
from importlib import import_module

_owner = import_module("alphaapollo.reasoning.verification.answers.text")
sys.modules[__name__] = _owner
