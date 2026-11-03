"""Compatibility alias for the canonical Core robotics recording mechanism."""

import sys

from alphacore.environments.robotics import recording as _provider

sys.modules[__name__] = _provider
