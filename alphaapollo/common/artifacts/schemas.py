"""Compatibility alias for the canonical alphacore.artifacts.schemas provider."""

import importlib
import sys

_owner = importlib.import_module("alphacore.artifacts.schemas")
sys.modules[__name__] = _owner
