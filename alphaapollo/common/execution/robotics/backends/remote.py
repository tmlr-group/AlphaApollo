"""Compatibility alias for the canonical Core robotics remote mechanism."""

import sys

from alphacore.environments.robotics import remote as _provider

sys.modules[__name__] = _provider
