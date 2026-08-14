"""Acquisition: where a raw snapshot comes from, independent of what is in it.

The first stage of ``acquire → decode → benchmark adaptation → validate → persist``.
A source declares a location; this layer turns that into bytes and knows nothing about
fields, answers, or benchmarks.

Every location here is *local*. Fetching from a dataset hub resolves a moving reference
and caches it, so two builds of the "same" source could differ across days. Vendoring a
snapshot first is what lets ``source_revision`` name an exact upstream commit.
"""

from __future__ import annotations

from importlib import resources
from pathlib import Path
from typing import Protocol, runtime_checkable

__all__ = ["FileLocation", "PackagedLocation", "RawLocation"]


@runtime_checkable
class RawLocation(Protocol):
    """Somewhere a snapshot can be read from."""

    @property
    def name(self) -> str:
        """Basename. Absolute paths stay out of digests: they differ per machine."""

    def read_bytes(self) -> bytes: ...


class PackagedLocation:
    """A snapshot shipped inside the distribution."""

    __slots__ = ("package", "filename")

    def __init__(self, package: str, filename: str) -> None:
        self.package = package
        self.filename = filename

    @property
    def name(self) -> str:
        return self.filename

    def read_bytes(self) -> bytes:
        return resources.files(self.package).joinpath(self.filename).read_bytes()

    def __repr__(self) -> str:
        return f"PackagedLocation({self.package!r}, {self.filename!r})"


class FileLocation:
    """A snapshot on disk, for corpora too large to ship in a wheel."""

    __slots__ = ("path",)

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    @property
    def name(self) -> str:
        return self.path.name

    def read_bytes(self) -> bytes:
        return self.path.read_bytes()

    def __repr__(self) -> str:
        return f"FileLocation({str(self.path)!r})"
