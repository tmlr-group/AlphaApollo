"""Compatibility alias for the canonical alphacore.environments.robotics.schemas provider."""

import importlib
import sys

_owner = importlib.import_module("alphacore.environments.robotics.schemas")
sys.modules[__name__] = _owner
