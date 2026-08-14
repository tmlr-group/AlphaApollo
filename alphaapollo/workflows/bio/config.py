"""Read the demo configuration and refuse the ones that cannot run.

Loads examples/configs/bio/*.yaml. The point of a config module rather than
argparse everywhere is that the whole run is describable in one file that can be
committed next to the run it produced.

Note what is NOT here: models.yaml. The two self-hosted planner/reviewer
endpoints it configured are cancelled -- both roles are Claude sonnet subagents
now, so there is no provider, revision or endpoint left to configure
(plan.md 5).

Scaffold: no implementation.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any


def load(path: Path) -> dict[str, Any]:
    """Parse one demo config and check every referenced path exists."""
    raise NotImplementedError("bio config loading is a v2 scaffold; see design.md 5")
