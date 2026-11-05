"""Compatibility import.

Canonical owner: ``alphaapollo.prompts.resolver``.
"""

import sys
from importlib import import_module

_owner = import_module("alphaapollo.prompts.resolver")
sys.modules[__name__] = _owner
