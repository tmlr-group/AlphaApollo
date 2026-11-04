"""Compatibility alias for the canonical Apollo workflow memory tools."""

import importlib
import sys

sys.modules[__name__] = importlib.import_module("alphaapollo.workflows.memory.tool_adapters")
