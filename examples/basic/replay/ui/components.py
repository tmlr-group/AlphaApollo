"""Compatibility import for the installed Core replay presentation."""

import sys
from importlib import import_module

sys.modules[__name__] = import_module("alphacore_gui.replay.components")
