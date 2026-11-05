"""Fetch and project Ensembl gene-locus annotations for the BIO examples.basic.replay."""

from __future__ import annotations

import argparse
import json
import time
import urllib.error
import urllib.request
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

ENSEMBL_LOOKUP_URL = "https://rest.ensembl.org/lookup/symbol/homo_sapiens?expand=1;format=full"


def fetch_ensembl_loci(symbols: Sequence[str], *, batch_size: int = 8) -> dict[str, Any]:
    """Fetch one batch of human gene symbols from the official Ensembl REST API."""

    requested = tuple(dict.fromkeys(str(symbol) for symbol in symbols))
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    records: dict[str, Any] = {}
    for offset in range(0, len(requested), batch_size):
        records.update(_fetch_ensembl_batch(requested[offset : offset + batch_size]))
    return _build_snapshot(requested, records)


def _build_snapshot(symbols: Sequence[str], records: Mapping[str, Any]) -> dict[str, Any]:
    loci = {
        symbol: locus
        for symbol in symbols
        if (locus := _project_gene(symbol, records.get(symbol))) is not None
    }
    return {
        "schema_version": 1,
        "provider": "Ensembl REST",
        "endpoint": ENSEMBL_LOOKUP_URL,
        "fetched_at": time.time(),
        "requested": len(symbols),
        "resolved": len(loci),
        "loci": loci,
    }


def _fetch_ensembl_batch(symbols: Sequence[str], *, attempts: int = 4) -> dict[str, Any]:
    body = json.dumps({"symbols": symbols}, separators=(",", ":")).encode()
    payload = None
    for attempt in range(attempts):
        request = urllib.request.Request(
            ENSEMBL_LOOKUP_URL,
            data=body,
            headers={
                "Accept": "application/json",
                "Connection": "close",
                "Content-Type": "application/json",
                "User-Agent": "AlphaApollo-Bio/Ensembl-locus-snapshot",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=90) as response:  # noqa: S310
                payload = json.load(response)
            break
        except (OSError, urllib.error.URLError):
            if attempt + 1 == attempts:
                raise
            time.sleep(1.5 * (attempt + 1))
    if not isinstance(payload, dict):
        raise ValueError("Ensembl batch response must be an object")
    return payload


def load_gene_locus_view(path: Path) -> dict[str, Any]:
    """Load a local annotation snapshot into the demo's explicit availability contract."""

    if not path.is_file():
        return {"available": False, "reason": "Ensembl locus snapshot is not available"}
    payload = json.loads(path.read_text(encoding="utf-8"))
    loci = payload.get("loci")
    if not isinstance(loci, Mapping):
        raise ValueError("Ensembl locus snapshot must contain a loci object")
    return {
        "available": True,
        "provider": payload["provider"],
        "fetched_at": payload["fetched_at"],
        "loci": dict(loci),
    }


def _project_gene(symbol: str, record: Any) -> dict[str, Any] | None:
    if not isinstance(record, Mapping):
        return None
    transcripts = record.get("Transcript", ())
    if not isinstance(transcripts, list) or not transcripts:
        return None
    canonical = str(record.get("canonical_transcript", "")).split(".", 1)[0]
    transcript = next(
        (
            item
            for item in transcripts
            if str(item.get("id", "")).split(".", 1)[0] == canonical
            or item.get("is_canonical") == 1
        ),
        max(transcripts, key=lambda item: len(item.get("Exon", ()))),
    )
    exons = transcript.get("Exon", ())
    if not isinstance(exons, list) or not exons:
        return None
    projected_exons = sorted(
        {
            (int(exon["start"]), int(exon["end"]))
            for exon in exons
            if isinstance(exon, Mapping) and "start" in exon and "end" in exon
        }
    )
    if not projected_exons:
        return None
    strand = int(record["strand"])
    return {
        "symbol": symbol,
        "assembly": str(record["assembly_name"]),
        "chromosome": str(record["seq_region_name"]),
        "gene_start": int(record["start"]),
        "gene_end": int(record["end"]),
        "strand": strand,
        "ensembl_gene_id": str(record["id"]),
        "transcript_id": str(transcript["id"]),
        "transcript_start": int(transcript["start"]),
        "transcript_end": int(transcript["end"]),
        "exons": [{"start": start, "end": end} for start, end in projected_exons],
    }


def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state-tool", type=Path)
    parser.add_argument("--symbols", nargs="+")
    parser.add_argument("--records-dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (args.state_tool is None) == (args.symbols is None):
        parser.error("provide exactly one of --state-tool or --symbols")
    symbols = args.symbols
    if args.state_tool is not None:
        config = json.loads(args.state_tool.read_text(encoding="utf-8"))
        symbols = config["candidates"]
    if args.records_dir is None:
        payload = fetch_ensembl_loci(symbols)
    else:
        records = {
            symbol: json.loads(
                (args.records_dir / f"ensembl-{symbol}.json").read_text(encoding="utf-8")
            )
            for symbol in symbols
        }
        payload = _build_snapshot(symbols, records)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"resolved {payload['resolved']}/{payload['requested']} gene loci")


if __name__ == "__main__":
    _main()


__all__ = ["ENSEMBL_LOOKUP_URL", "fetch_ensembl_loci", "load_gene_locus_view"]
