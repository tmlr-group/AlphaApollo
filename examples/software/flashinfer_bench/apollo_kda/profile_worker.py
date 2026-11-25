"""Compatibility import; implementation lives in the unified FlashInfer layout."""
import importlib
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
_implementation = importlib.import_module("flashinfer_bench.tools.ncu.profile_worker")
if __name__ != "__main__":
    sys.modules[__name__] = _implementation
else:
    _implementation.main()
