"""The optional analysis image packages existing fixed operations only."""

from pathlib import Path


def test_analysis_builder_has_no_checkpoint_or_retrieval_dependency():
    directory = Path(__file__).resolve().parents[4] / "examples/bio"
    builder = (directory / "build_analysis_image.sh").read_text()
    image = (directory / "Containerfile.analysis").read_text()
    for module in (
        "_analysis",
        "analysis.py",
        "analysis_operation.py",
        "response_matrix.py",
        "container_entrypoint.py",
    ):
        assert f"domains/bio/tools/{module}" in builder
    for unrelated in (
        "state_operation.py",
        "retrieval_operation.py",
        "chemistry_operation.py",
        "STATE_MODEL_DIR",
    ):
        assert unrelated not in builder
    assert "USER 65532:65532" in image
    assert "sha256:2c941e860699f878900b0edc2403613c234d4b32eda3cc9fa7036991a2a63c4a" in image
    assert "scanpy==1.12.3" in image
    assert "/opt/analysis-packages.txt" in image
