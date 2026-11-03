"""Exact compatibility alias for the canonical Core mechanism."""

import importlib
import sys

sys.modules[__name__] = importlib.import_module("alphacore.artifacts.store")
