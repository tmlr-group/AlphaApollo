"""Compatibility entry point for the unified FlashInfer pipeline."""
import importlib
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
_implementation = importlib.import_module("flashinfer_bench.agents.apollo")
if __name__ == "__main__":
    _implementation.main()
else:
    sys.modules[__name__] = _implementation
