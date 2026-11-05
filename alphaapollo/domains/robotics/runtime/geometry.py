"""Compatibility alias for the canonical alphacore.environments.robotics.geometry provider."""

import importlib
import sys

_owner = importlib.import_module("alphacore.environments.robotics.geometry")
sys.modules[__name__] = _owner
