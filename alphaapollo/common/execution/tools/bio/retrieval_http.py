"""Compatibility import.

Canonical owner: ``alphaapollo.domains.bio.tools.retrieval_http``.
"""

import sys
from importlib import import_module

_owner = import_module("alphaapollo.domains.bio.tools.retrieval_http")
sys.modules[__name__] = _owner
