"""alphaapollo.schema — frozen HLD §3 cross-module bus (public surface).

Re-exports the public data-contract surface from ``enums``, ``refs``, ``models``.
This barrel is the frozen public bus; downstream phases import from here.

Import direction (circular-import-safe): enums -> refs -> models -> __init__.
Does NOT import ``export``/``ingest`` — those are utilities that pull in
``datasets``/``json`` at import time and are not part of the data-contract surface
(PATTERNS.md ``__init__.py``). NO verl import (XCUT-02).
"""

from __future__ import annotations
