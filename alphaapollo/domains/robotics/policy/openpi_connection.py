"""Compatibility alias for the canonical Core VLA openpi_connection provider."""

import importlib
import sys

from alphaapollo._installed_bootstrap import installed_package

installed_package("alphacore")
_owner = importlib.import_module("alphacore.generation.vla.openpi_connection")
sys.modules[__name__] = _owner
