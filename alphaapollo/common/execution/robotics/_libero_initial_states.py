"""Compatibility alias for Core's LIBERO initial-state reader."""

import importlib
import sys

_owner = importlib.import_module("alphacore.environments.robotics._libero_initial_states")
sys.modules[__name__] = _owner
