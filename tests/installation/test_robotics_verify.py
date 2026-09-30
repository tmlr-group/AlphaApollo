"""Source-verification contracts for LIBERO harness images."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "robotics_verify", ROOT / "requirements/robotics/verify.py"
)
assert SPEC is not None and SPEC.loader is not None
verify = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(verify)


@pytest.mark.parametrize(
    ("environment", "source", "revision"),
    [
        ("libero", "libero", verify.LIBERO_REVISION),
        ("liberopro", "liberopro", verify.LIBEROPRO_REVISION),
    ],
)
def test_verifier_checks_harness_and_selected_simulator(
    monkeypatch: pytest.MonkeyPatch,
    environment: str,
    source: str,
    revision: str,
) -> None:
    calls: list[tuple[object, ...]] = []
    monkeypatch.setattr(verify, "_verify_checkout", lambda *args, **kwargs: calls.append(args))
    monkeypatch.setattr(verify.importlib.metadata, "version", lambda name: "installed")
    monkeypatch.setattr(
        verify.importlib.metadata,
        "distribution",
        lambda name: SimpleNamespace(
            read_text=lambda filename: (
                '{"url":"https://github.com/Physical-Intelligence/openpi.git",'
                '"subdirectory":"packages/openpi-client",'
                '"vcs_info":{"vcs":"git","commit_id":"' + verify.OPENPI_REVISION + '"}}'
            ),
            locate_file=lambda filename: Path("/installed/openpi_client"),
        ),
    )
    monkeypatch.setattr(
        verify.importlib,
        "import_module",
        lambda name: SimpleNamespace(__file__="/installed/openpi_client/__init__.py"),
    )

    versions = verify.verify_environment(environment)

    assert [(call[0], call[1]) for call in calls] == [
        ("vla-evaluation-harness", verify.HARNESS_REVISION),
        (source, revision),
    ]
    assert versions == {name: "installed" for name in verify.DISTRIBUTIONS}


def test_openpi_client_requires_pinned_direct_source(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        verify.importlib.metadata,
        "distribution",
        lambda name: SimpleNamespace(
            read_text=lambda filename: (
                '{"url":"https://pypi.example/openpi-client",'
                '"vcs_info":{"vcs":"git","commit_id":"' + verify.OPENPI_REVISION + '"}}'
            ),
            locate_file=lambda filename: Path("/installed/openpi_client"),
        ),
    )

    with pytest.raises(verify.VerificationError, match="pinned official"):
        verify._verify_openpi_client()


def test_verifier_rejects_foreign_import(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from alphaapollo.common.execution.robotics import sources

    checkout = tmp_path / "checkout"
    checkout.mkdir()
    (checkout / "setup.py").write_text("", encoding="utf-8")
    monkeypatch.setattr(sources, "source", lambda name: checkout)
    monkeypatch.setattr(
        verify,
        "_git",
        lambda *args: verify.LIBERO_REVISION if args[-1] == "HEAD" else "",
    )
    monkeypatch.setattr(
        verify.importlib,
        "import_module",
        lambda name: SimpleNamespace(__file__=str(tmp_path / "foreign/__init__.py")),
    )

    with pytest.raises(verify.VerificationError, match="official source"):
        verify._verify_checkout(
            "libero",
            verify.LIBERO_REVISION,
            ("setup.py",),
            import_name="libero.libero",
        )


def test_main_does_not_report_readiness_after_a_source_failure(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def fail(environment: str) -> dict[str, str]:
        raise verify.VerificationError("revision mismatch")

    monkeypatch.setattr(verify, "verify_environment", fail)
    assert verify.main(["--env", "libero"]) == 1
    output = capsys.readouterr()
    assert "revision mismatch" in output.err
    assert "passed" not in output.out


def test_main_names_the_unexercised_runtime_boundary(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(verify, "verify_environment", lambda environment: {})
    assert verify.main(["--env", "liberopro"]) == 0
    assert "Scene reset/step and policy execution were not exercised." in capsys.readouterr().out
