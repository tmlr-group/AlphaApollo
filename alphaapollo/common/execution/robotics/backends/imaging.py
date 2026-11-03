"""Compatibility alias for the canonical Core robotics imaging mechanism."""

import sys

from alphacore.environments.robotics import imaging as _provider

sys.modules[__name__] = _provider
