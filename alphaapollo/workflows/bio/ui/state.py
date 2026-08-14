"""What the Workbench is currently showing.

Session state only -- which run, which round, which artifact is open. No domain
state lives here: the run directory is the single source of truth, and the UI
must stay able to lose all of this without losing anything.

Scaffold: no implementation.
"""

from __future__ import annotations
