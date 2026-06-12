"""Standing static guard for Phase 12 / D-06: pyproject.toml self-containment invariants.

Asserts:
  - ``requires-python`` is >= 3.10 (INSTALL-03 / D-05).
  - ``orjson`` is declared in [project].dependencies (INSTALL-02 / D-03).
  - No bare ``verl`` PyPI dependency appears in [project].dependencies (INSTALL-01).
  - ``installation.sh`` step order matches INSTALL.md (submodule → verl --no-deps → -e .).

Running
-------
Direct:   python tests/poc-scaffold/test_pyproject_self_containment_guard.py
Via pytest:  pytest tests/poc-scaffold/test_pyproject_self_containment_guard.py -q

Environment note: run under the ``verl`` conda env:
    /data1/xiao/envs/miniconda3/envs/verl/bin/python tests/poc-scaffold/test_pyproject_self_containment_guard.py
"""
from __future__ import annotations

import tomllib
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PYPROJECT = REPO / "pyproject.toml"
INSTALL_SH = REPO / "installation.sh"


def _bare_verl_deps(pyproject_text: str) -> list[str]:
    """Return any bare `verl` entries in [project].dependencies (tomllib-scoped).

    Scoping to [project].dependencies (not the whole file) avoids false positives from the
    verl-as-not-PyPI comment block and the ruff isort `known-first-party = ["verl"]` line,
    both of which contain the substring "verl" but are NOT dependency declarations.
    """
    deps = tomllib.loads(pyproject_text).get("project", {}).get("dependencies", [])
    return [
        d
        for d in deps
        if d == "verl"
        or d.startswith(("verl==", "verl>", "verl<", "verl~", "verl!", "verl["))
    ]


# ---------------------------------------------------------------------------
# Primary guards: read the real tracked files and assert the invariants.
# ---------------------------------------------------------------------------

def test_requires_python_is_at_least_310():
    """pyproject.toml declares requires-python >= 3.10 (INSTALL-03 / D-05)."""
    text = PYPROJECT.read_text()
    assert 'requires-python = ">=3.10"' in text, (
        "pyproject.toml requires-python is not >=3.10 — update it per D-05.\n"
        f"Current content excerpt:\n{[l for l in text.splitlines() if 'requires-python' in l]}"
    )


def test_orjson_in_core_dependencies():
    """pyproject.toml lists orjson in [project].dependencies (INSTALL-02 / D-03)."""
    text = PYPROJECT.read_text()
    assert '"orjson"' in text, (
        "orjson not found in pyproject.toml dependencies — add it per D-03 so "
        "`pip install -e .` always provides it."
    )


def test_no_bare_verl_pypi_dep():
    """[project].dependencies declares no bare `verl` PyPI dependency (INSTALL-01).

    tomllib-scoped to [project].dependencies — a full-file regex would falsely match the
    verl-as-not-PyPI comment block and the ruff isort `known-first-party = ["verl"]` line.
    """
    bare = _bare_verl_deps(PYPROJECT.read_text())
    assert not bare, (
        "pyproject.toml has a bare verl PyPI dependency in [project].dependencies — "
        "this breaks INSTALL-01.\n"
        f"Matched: {bare}\nverl must be installed editable from the submodule only."
    )


def test_installation_sh_step_order():
    """installation.sh follows INSTALL.md ordering: submodule init → verl --no-deps → pip install -e (INSTALL-01)."""
    text = INSTALL_SH.read_text()
    lines = text.splitlines()
    # Find line indices for the three load-bearing steps.
    submodule_idx = next((i for i, l in enumerate(lines) if "submodule update" in l), None)
    verl_nodeps_idx = next((i for i, l in enumerate(lines) if "third_party/verl" in l and "--no-deps" in l), None)
    alphaapollo_install_idx = next((i for i, l in enumerate(lines) if "pip install -e" in l and "third_party/verl" not in l), None)
    assert submodule_idx is not None, "installation.sh: `git submodule update` step not found."
    assert verl_nodeps_idx is not None, "installation.sh: `pip install -e third_party/verl --no-deps` step not found."
    assert alphaapollo_install_idx is not None, "installation.sh: AlphaApollo `pip install -e .` step not found."
    assert submodule_idx < verl_nodeps_idx < alphaapollo_install_idx, (
        "installation.sh step order violates INSTALL.md: expected submodule → verl --no-deps → pip install -e .\n"
        f"Found at lines {submodule_idx}, {verl_nodeps_idx}, {alphaapollo_install_idx} (0-indexed)."
    )


# ---------------------------------------------------------------------------
# Teeth check: guard logic MUST detect a planted bare verl dep.
# Writes ONLY to a tempfile.TemporaryDirectory() — never into REPO.
# ---------------------------------------------------------------------------

def test_guard_detects_bare_verl_dep():
    """Guard logic flags a planted bare verl dep in [project].dependencies (teeth check) — temp dir only."""
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        planted = Path(d) / "fake_pyproject.toml"
        planted.write_text('[project]\ndependencies = [\n    "verl==0.9.0",\n]\n')
        bare = _bare_verl_deps(planted.read_text())
    assert bare, "Guard failed to detect a planted bare verl dep — its scan logic is broken."


if __name__ == "__main__":
    import pytest as _pt
    raise SystemExit(_pt.main([__file__, "-q", "-p", "no:cacheprovider"]))
