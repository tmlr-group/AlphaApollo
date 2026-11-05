"""Compatibility import.

Canonical owner: ``alphaapollo.integrations.diana.grading.bio.config``.
"""

import sys
from importlib import import_module

_owner = import_module("alphaapollo.integrations.diana.grading.bio.config")
sys.modules[__name__] = _owner
