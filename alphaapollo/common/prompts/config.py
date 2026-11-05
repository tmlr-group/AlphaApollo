"""Compatibility import.

Canonical owner: ``alphaapollo.prompts.config``.
"""

import sys
from importlib import import_module

_owner = import_module("alphaapollo.prompts.config")
sys.modules[__name__] = _owner
