"""Read-only checks over a finished run's evidence.

Read-only is structural, not a request: this module is given no tool access, so
it cannot re-run a model, touch held-out data, or edit a metric. That is the same
guarantee the reviewer role gets, by the same means (plan.md 5).

Checks to implement, from design.md 3.1: every claim cites an artifact that
exists; every metric traces to a scored round; no prediction is compared against
data the model was trained on.

Scaffold: no implementation.
"""

from __future__ import annotations

from pathlib import Path


def check(run_dir: Path) -> list[dict]:
    """Return one record per check: what was checked, and whether it held."""
    raise NotImplementedError("evidence checks are a v2 scaffold; see design.md 3.1")
