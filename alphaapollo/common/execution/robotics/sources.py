"""Core source discovery with the historical Apollo checkout fallback."""

from pathlib import Path

from alphacore.environments.robotics.sources import VERSIONS, git_output
from alphacore.environments.robotics.sources import source as _source


def source(name: str) -> Path:
    return _source(name, default_root=Path(__file__).resolve().parents[4] / "third_party")


__all__ = ["VERSIONS", "git_output", "source"]
