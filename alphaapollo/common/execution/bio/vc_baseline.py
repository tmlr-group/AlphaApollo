"""Compatibility import.

Canonical owner: ``alphaapollo.domains.bio.runtime.vc_baseline``.
"""

import sys
from importlib import import_module

_owner = import_module("alphaapollo.domains.bio.runtime.vc_baseline")
sys.modules[__name__] = _owner
