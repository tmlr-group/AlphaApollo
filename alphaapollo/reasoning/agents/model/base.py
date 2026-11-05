"""Compatibility module for the canonical Core generation mechanism."""

import importlib
import sys

_owner = importlib.import_module("alphacore.generation.base")
sys.modules[__name__] = _owner
