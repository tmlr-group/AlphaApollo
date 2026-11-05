"""Compatibility import.

Canonical owner: ``alphaapollo.domains.robotics.tools.control_body``.
"""

import sys
from importlib import import_module

_owner = import_module("alphaapollo.domains.robotics.tools.control_body")
sys.modules[__name__] = _owner
