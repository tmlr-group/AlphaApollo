"""Decoding: bytes to rows, independent of where the bytes came from or what they mean.

The second stage of ``acquire → decode → benchmark adaptation → validate → persist``.
A decoder knows a serialization format and nothing else: no field names, no answers, no
benchmarks. Adding a format is one entry here and changes no adapter.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from io import BytesIO
from typing import Any, Protocol, runtime_checkable

__all__ = ["JsonlDecoder", "ParquetDecoder", "RowDecoder", "decoder_for"]


@runtime_checkable
class RowDecoder(Protocol):
    """Turns a snapshot's bytes into flat rows, in file order."""

    format_name: str

    def decode(self, payload: bytes) -> Iterator[dict[str, Any]]: ...


class JsonlDecoder:
    """One flat JSON object per line."""

    __slots__ = ()
    format_name = "jsonl"

    def decode(self, payload: bytes) -> Iterator[dict[str, Any]]:
        for line in payload.decode("utf-8").splitlines():
            line = line.strip()
            if line:
                yield json.loads(line)


class ParquetDecoder:
    """The format most benchmarks are actually published in.

    ``pyarrow`` is imported lazily, so the package installs and imports without it and
    only a source that needs it pays. Row order is file order, which ``source_order``
    depends on.
    """

    __slots__ = ()
    format_name = "parquet"

    def decode(self, payload: bytes) -> Iterator[dict[str, Any]]:
        try:
            import pyarrow.parquet as pq
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError(
                "reading Parquet needs pyarrow; "
                "install it with `pip install 'alphaapollo[data-parquet]'`"
            ) from exc

        yield from pq.read_table(BytesIO(payload)).to_pylist()


_DECODERS: dict[str, RowDecoder] = {
    decoder.format_name: decoder for decoder in (JsonlDecoder(), ParquetDecoder())
}


def decoder_for(format_name: str) -> RowDecoder:
    try:
        return _DECODERS[format_name]
    except KeyError:
        raise ValueError(
            f"unknown snapshot format {format_name!r}; supported: {sorted(_DECODERS)}"
        ) from None
