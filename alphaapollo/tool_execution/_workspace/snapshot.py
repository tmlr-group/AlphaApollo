"""Exact compatibility alias for Core workspace mechanisms."""

import importlib
import sys

sys.modules[__name__] = importlib.import_module("alphacore.execution.workspace.snapshot")
