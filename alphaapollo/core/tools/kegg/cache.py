"""Filesystem cache helpers for KEGG responses and parsed records."""
from __future__ import annotations

from dataclasses import asdict, is_dataclass
import hashlib
import json
from pathlib import Path
import time
from typing import Any, Iterable

from .models import (
    KeggDrugTargetRecord,
    KeggGeneRecord,
    KeggKoRecord,
    KeggModuleRecord,
    KeggPathwayRecord,
    KeggRecord,
)

__all__ = ["build_cache_key", "KeggCache", "FileSystemKeggCache"]

_RECORD_TYPES: dict[str, type[KeggRecord]] = {
    "KeggRecord": KeggRecord,
    "KeggPathwayRecord": KeggPathwayRecord,
    "KeggGeneRecord": KeggGeneRecord,
    "KeggKoRecord": KeggKoRecord,
    "KeggModuleRecord": KeggModuleRecord,
    "KeggDrugTargetRecord": KeggDrugTargetRecord,
}


def _normalize_parts(parts: Iterable[Any]) -> list[str]:
    return [str(part).strip() for part in parts if str(part).strip()]


def build_cache_key(operation: str, args: Iterable[Any], option: str | None = None) -> str:
    """Build a deterministic cache key for a KEGG operation."""
    normalized_args = _normalize_parts(args)
    normalized_option = str(option).strip() if option is not None else ""
    key_payload = {
        "operation": str(operation).strip(),
        "args": normalized_args,
        "option": normalized_option,
    }
    digest = hashlib.sha256(
        json.dumps(key_payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    ).hexdigest()[:20]
    slug_bits = [key_payload["operation"], *normalized_args]
    if normalized_option:
        slug_bits.append(normalized_option)
    slug = "__".join(bit.replace("/", "_").replace(" ", "_") for bit in slug_bits if bit)
    return f"{slug}__{digest}"


class KeggCache:
    """Protocol-like base class for KEGG cache backends."""

    enabled: bool = True
    refresh: bool = False
    ttl_seconds: int | None = None

    def get_raw(self, operation: str, args: Iterable[Any], option: str | None = None) -> str | None:  # pragma: no cover - interface
        raise NotImplementedError

    def set_raw(self, operation: str, args: Iterable[Any], payload: str, option: str | None = None) -> None:  # pragma: no cover - interface
        raise NotImplementedError

    def get_parsed(self, operation: str, args: Iterable[Any], option: str | None = None) -> KeggRecord | None:  # pragma: no cover - interface
        raise NotImplementedError

    def set_parsed(self, operation: str, args: Iterable[Any], record: KeggRecord, option: str | None = None) -> None:  # pragma: no cover - interface
        raise NotImplementedError


class FileSystemKeggCache(KeggCache):
    """Filesystem-backed KEGG cache with separate raw and parsed stores."""

    def __init__(
        self,
        root: str | Path = ".cache/alphaapollo/kegg",
        *,
        enabled: bool = True,
        refresh: bool = False,
        ttl_seconds: int | None = None,
    ) -> None:
        self.root = Path(root)
        self.enabled = enabled
        self.refresh = refresh
        self.ttl_seconds = ttl_seconds

    def get_raw_key(self, operation: str, args: Iterable[Any], option: str | None = None) -> str:
        return f"raw/{build_cache_key(operation, args, option)}.txt"

    def get_parsed_key(self, operation: str, args: Iterable[Any], option: str | None = None) -> str:
        return f"parsed/{build_cache_key(operation, args, option)}.json"

    def _raw_path(self, operation: str, args: Iterable[Any], option: str | None = None) -> Path:
        return self.root / self.get_raw_key(operation, args, option)

    def _parsed_path(self, operation: str, args: Iterable[Any], option: str | None = None) -> Path:
        return self.root / self.get_parsed_key(operation, args, option)

    def _write_text(self, path: Path, payload: str) -> None:
        if not self.enabled:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(payload, encoding="utf-8")

    def _read_text(self, path: Path) -> str | None:
        if not path.exists():
            return None
        if self.ttl_seconds is not None:
            age_seconds = max(0.0, (time.time_ns() - path.stat().st_mtime_ns) / 1_000_000_000)
            if age_seconds > self.ttl_seconds and not self.refresh:
                return None
        return path.read_text(encoding="utf-8")

    def get_raw(self, operation: str, args: Iterable[Any], option: str | None = None) -> str | None:
        return self._read_text(self._raw_path(operation, args, option))

    def set_raw(self, operation: str, args: Iterable[Any], payload: str, option: str | None = None) -> None:
        self._write_text(self._raw_path(operation, args, option), payload)

    def _encode_record(self, record: KeggRecord) -> dict[str, Any]:
        record_type = record.__class__.__name__
        payload = asdict(record) if is_dataclass(record) else dict(record.__dict__)
        return {"record_type": record_type, "payload": payload}

    def _decode_record(self, data: dict[str, Any]) -> KeggRecord:
        record_type = data.get("record_type", "KeggRecord")
        payload = dict(data.get("payload", {}))
        record_cls = _RECORD_TYPES.get(record_type, KeggRecord)
        tuple_fields = {
            "aliases",
            "gene_ids",
            "ko_ids",
            "pathway_ids",
            "orthology_ids",
            "evidence",
        }
        for field_name in tuple_fields:
            if field_name in payload and isinstance(payload[field_name], list):
                payload[field_name] = tuple(payload[field_name])
        return record_cls(**payload)

    def get_parsed(self, operation: str, args: Iterable[Any], option: str | None = None) -> KeggRecord | None:
        path = self._parsed_path(operation, args, option)
        raw_text = self._read_text(path)
        if raw_text is None:
            return None
        return self._decode_record(json.loads(raw_text))

    def set_parsed(self, operation: str, args: Iterable[Any], record: KeggRecord, option: str | None = None) -> None:
        payload = json.dumps(self._encode_record(record), ensure_ascii=False, sort_keys=True)
        self._write_text(self._parsed_path(operation, args, option), payload)
