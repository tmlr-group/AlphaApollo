"""Negative meta-test: gate catches a reintroduced stale `reward_score.math` import (D-03/SC3).

Materializes a synthetic module containing ``from verl.utils.reward_score.math import remove_boxed``
in a temporary file (OS temp dir only — never the repo source tree), runs it in a fresh subprocess,
and asserts the exit code is non-zero.  This proves the full-import smoke gate (IMPORT-02) would
catch the exact reintroduced-stale-import failure mode before it reaches runtime.

Key properties:
- Touches NO real source file — the stale snippet lives only in a tempfile.
- The tempfile is written to the OS temp dir (tempfile.gettempdir()) and deleted in a ``finally``
  block; ``git status`` shows no stray .py after the test completes.
- Runs GPU-free, CPU-only, under the verl conda env.
- Dual-runnable: ``python tests/poc-scaffold/test_import_negative_meta.py`` and
  ``pytest tests/poc-scaffold/test_import_negative_meta.py -q`` both exit 0 when the test passes.

Run instructions::

    python tests/poc-scaffold/test_import_negative_meta.py
    pytest tests/poc-scaffold/test_import_negative_meta.py -q

Constraint: must run under the verl conda env — base/alphaapollo envs resolve
alphaapollo to a different fork checkout and will fail on import resolution.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def test_stale_math_import_is_caught():
    """Gate catches reintroduced `from verl.utils.reward_score.math import ...` — returncode != 0 (D-03/SC3)."""
    stale_src = "from verl.utils.reward_score.math import remove_boxed\n"
    with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
        f.write(stale_src)
        tmp_path = f.name
    try:
        # Verify temp file is outside the repo source tree (T-11-03 mitigation).
        assert not Path(tmp_path).is_relative_to(REPO), (
            f"Temp file landed inside the repo: {tmp_path}; expected OS temp dir"
        )
        result = subprocess.run(
            [sys.executable, tmp_path],
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert result.returncode != 0, (
            "Expected stale `reward_score.math` import to FAIL but subprocess exited 0 — "
            "verl.utils.reward_score.math may have been re-added; check third_party/verl."
        )
        assert "math" in result.stderr.lower(), (
            "Subprocess failed but stderr does not name the offending module:\n" + result.stderr
        )
    finally:
        os.unlink(tmp_path)


if __name__ == "__main__":
    import pytest as _pt
    raise SystemExit(_pt.main([__file__, "-q", "-p", "no:cacheprovider"]))
