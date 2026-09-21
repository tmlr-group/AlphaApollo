"""Installed deployment resources for the pinned LIBERO OpenPI service.

The OpenPI checkout and its isolated interpreter remain operator-owned. No
model package is imported by this entry point or installed into AlphaApollo.
"""

from __future__ import annotations

import os
from pathlib import Path

SERVICE_ROOT = Path(__file__).resolve().parent


def main() -> None:
    """Launch the packaged service using the existing shell CLI."""

    import sys

    os.execvp("bash", ["bash", str(SERVICE_ROOT / "serve_openpi_server.sh"), *sys.argv[1:]])
