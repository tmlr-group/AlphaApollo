"""Compatibility import.

Canonical owner: ``alphaapollo.domains.bio.tools.chemistry_operation``.
"""

import sys
from importlib import import_module

_owner = import_module("alphaapollo.domains.bio.tools.chemistry_operation")
sys.modules[__name__] = _owner
