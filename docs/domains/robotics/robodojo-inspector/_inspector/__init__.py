"""Internal implementation modules for the RoboDojo Harness Inspector server.

``server.py`` is the supported CLI entry point and public facade; the modules
in this package own the underlying parsing, kinematics, metrics, diagnostics,
catalog indexing, and HTTP transport implementations.
"""

from __future__ import annotations
