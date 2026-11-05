"""Compatibility import.

Canonical owner: ``alphaapollo.domains.bio.tools.research_protocol``.
"""

import sys
from importlib import import_module

_owner = import_module("alphaapollo.domains.bio.tools.research_protocol")
sys.modules[__name__] = _owner
