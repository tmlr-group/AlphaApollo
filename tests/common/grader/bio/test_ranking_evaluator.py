"""Protected evaluator image construction uses offline Podman and cleans its context."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from alphaapollo.common.grader.bio import load_packaged_bio_grading_config
from alphaapollo.common.grader.bio.ranking_evaluator import build_ranking_evaluator


def test_evaluator_image_build_disables_network(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[list[str]] = []

    def run(argv: list[str], **_: object) -> SimpleNamespace:
        calls.append(argv)
        stdout = f"sha256:{'c' * 64}\n" if argv[1:3] == ["image", "inspect"] else ""
        return SimpleNamespace(returncode=0, stdout=stdout, stderr="")

    monkeypatch.setattr("alphaapollo.common.grader.bio.ranking_evaluator.subprocess.run", run)

    build_ranking_evaluator(
        labels={"G1": True, "G2": False},
        phenotype="target",
        split_column="split",
        grading=load_packaged_bio_grading_config(),
    )

    assert calls[0][0:4] == ["podman", "build", "--network=none", "--pull=false"]
