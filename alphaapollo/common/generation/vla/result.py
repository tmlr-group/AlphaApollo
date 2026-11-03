"""Compatibility alias for the canonical Core VLA result provider."""

import importlib
import sys

from alphaapollo._installed_bootstrap import installed_package

installed_package("alphacore")
_owner = importlib.import_module("alphacore.generation.vla.result")
sys.modules[__name__] = _owner
