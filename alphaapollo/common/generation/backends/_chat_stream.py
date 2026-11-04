"""Compatibility module for the canonical Core generation mechanism."""

import importlib
import sys

_owner = importlib.import_module("alphacore.generation.backends._chat_stream")
sys.modules[__name__] = _owner
