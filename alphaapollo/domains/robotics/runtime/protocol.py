"""Compatibility alias for the canonical alphacore.environments.robotics.protocol provider."""

import importlib
import sys

_owner = importlib.import_module("alphacore.environments.robotics.protocol")
sys.modules[__name__] = _owner
