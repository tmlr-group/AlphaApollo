"""Compatibility import.

Canonical owner: ``alphaapollo.tool_execution.tools.web.web_search``.
"""

import sys
from importlib import import_module

_owner = import_module("alphaapollo.tool_execution.tools.web.web_search")
sys.modules[__name__] = _owner
