"""Compatibility command for the packaged LIBERO OpenPI service.

Run as a file with the isolated OpenPI interpreter; AlphaApollo need not be
installed in that interpreter. The implementation ships with AlphaApollo.
"""

from __future__ import annotations

import os
import runpy
from pathlib import Path

if __name__ == "__main__":
    checkout = Path(__file__).resolve().parents[3]
    os.environ.setdefault("ALPHAAPOLLO_OPENPI_SOURCE", str(checkout / "third_party/openpi"))
    runpy.run_path(
        str(checkout / "alphaapollo/common/generation/vla/serving/openpi_libero/openpi_policy_server.py"),
        run_name="__main__",
    )
