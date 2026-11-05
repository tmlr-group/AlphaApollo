"""Compatibility alias for the canonical alphacore.environments.robotics.orientation provider."""

import importlib
import sys

_owner = importlib.import_module("alphacore.environments.robotics.orientation")
sys.modules[__name__] = _owner
