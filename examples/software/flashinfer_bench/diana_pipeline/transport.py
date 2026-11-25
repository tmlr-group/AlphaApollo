"""Compatibility alias for the FlashInfer Pi transport."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from flashinfer_bench.agents import pi_transport as _implementation
sys.modules[__name__] = _implementation
