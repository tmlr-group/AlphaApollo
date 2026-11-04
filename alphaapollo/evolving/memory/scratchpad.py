"""Compatibility alias for the canonical Apollo workflow memory policy."""

import importlib
import sys

sys.modules[__name__] = importlib.import_module("alphaapollo.workflows.memory.scratchpad")
