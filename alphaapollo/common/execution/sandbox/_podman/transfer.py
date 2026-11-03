"""Compatibility alias for the canonical Core execution mechanism."""

import importlib
import sys

sys.modules[__name__] = importlib.import_module("alphacore.execution.sandbox._podman.transfer")
