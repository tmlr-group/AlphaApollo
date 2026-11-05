"""Isolated stdlib launchers load only this interpreter's explicit packages."""

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def _run(code):
    return subprocess.run(
        [
            sys.executable,
            "-I",
            "-S",
            "-c",
            "import sys; sys.path.insert(0, sys.argv.pop(1)); " + code,
            str(ROOT),
        ],
        capture_output=True,
        text=True,
        timeout=10,
    )


def test_site_disabled_bootstrap_resolves_current_interpreter_installation():
    result = _run(
        "import json; from alphaapollo._installed_bootstrap "
        "import installed_package, _site_packages; "
        "before=list(sys.path); module=installed_package('alphacore'); "
        "assert before == sys.path; "
        "assert not any(n.split('.')[0] in "
        "{'pydantic','numpy','jax','openpi','alphahebe','alphadiana'} "
        "for n in sys.modules); "
        "print(json.dumps({'origin':module.__file__, 'roots':[str(p) for p in _site_packages()]}))"
    )
    assert result.returncode == 0, result.stderr
    value = json.loads(result.stdout)
    assert any(Path(value["origin"]).is_relative_to(Path(root)) for root in value["roots"])
    assert "site-packages/alphacore/__init__.py" in value["origin"]


def test_absent_installed_package_refuses_without_source_fallback(tmp_path):
    result = _run(
        "from pathlib import Path; import alphaapollo._installed_bootstrap as b; "
        f"b._site_packages=lambda:(Path({str(tmp_path)!r}),); "
        "b.installed_package('alphacore')"
    )
    assert result.returncode != 0
    assert "Install the alphacore wheel in this interpreter's environment" in result.stderr


def test_bootstrap_rejects_unrelated_package_names():
    result = _run(
        "from alphaapollo._installed_bootstrap import installed_package; installed_package('numpy')"
    )
    assert result.returncode != 0
    assert "unsupported bootstrap package" in result.stderr
