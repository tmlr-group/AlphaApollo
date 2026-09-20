"""CLI compatibility and optional dependency boundaries for SAM3 serving."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from alphaapollo.common.execution.tools.robotics.serving import sam3


def test_module_help_without_model_or_mcp_dependencies(tmp_path: Path) -> None:
    script = """
import runpy, sys
sys.path.insert(0, sys.argv.pop(1))
for name in ('torch', 'transformers', 'mcp'):
    sys.modules[name] = None
import alphaapollo.common.execution.tools.robotics
runpy.run_module('alphaapollo.common.execution.tools.robotics.serving.sam3',
                run_name='__main__')
"""
    result = subprocess.run(
        [sys.executable, "-I", "-c", script, str(Path(__file__).resolve().parents[6]), "--help"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    for flag in ("--host", "--port", "--model-path", "--artifact-root", "--device"):
        assert flag in result.stdout


@pytest.mark.parametrize("custom", [False, True])
def test_main_preserves_options_and_streamable_http_transport(
    monkeypatch, tmp_path, custom
) -> None:
    calls = []

    def build_server(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(run=lambda **kwargs: calls.append(kwargs))

    argv = [
        "alphaapollo-sam3",
        "--model-path",
        "model with spaces",
        "--artifact-root",
        str(tmp_path),
    ]
    if custom:
        argv += ["--host", "localhost", "--port", "8123", "--device", "cuda"]
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(sam3, "build_server", build_server)

    sam3.main()

    assert calls == [
        {
            "host": "localhost" if custom else "127.0.0.1",
            "port": 8123 if custom else 8003,
            "model_path": "model with spaces",
            "artifact_root": tmp_path,
            "device": "cuda" if custom else "cpu",
        },
        {"transport": "streamable-http"},
    ]


def test_missing_required_flags_fail_before_model_loading(monkeypatch) -> None:
    monkeypatch.setattr(sys, "argv", ["alphaapollo-sam3"])
    monkeypatch.setattr(sam3, "build_server", lambda **_: pytest.fail("server must not start"))
    with pytest.raises(SystemExit) as error:
        sam3.main()
    assert error.value.code == 2
