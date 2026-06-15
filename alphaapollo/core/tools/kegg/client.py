"""Public KEGG REST client boundary."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence
from urllib.parse import quote

from .errors import KeggError, KeggNotFoundError, KeggParseError
from .transport import KeggTransport, StdlibKeggTransport

__all__ = ["KeggClient"]

_DEFAULT_BASE_URL = "https://rest.kegg.jp"


@dataclass
class KeggClient:
    """Lightweight adapter for KEGG REST operations."""

    transport: KeggTransport | None = None
    base_url: str = _DEFAULT_BASE_URL
    timeout: float = 30.0

    def __post_init__(self) -> None:
        if self.transport is None:
            self.transport = StdlibKeggTransport(timeout=self.timeout)
        self.base_url = self.base_url.rstrip("/")

    def _build_url(self, operation: str, *parts: str) -> str:
        encoded_parts = "/".join(quote(part, safe=":,+-_.") for part in parts if part is not None and part != "")
        if encoded_parts:
            return f"{self.base_url}/{operation}/{encoded_parts}"
        return f"{self.base_url}/{operation}"

    def _normalize_payload(self, payload: str | None, url: str) -> str:
        if payload is None:
            raise KeggParseError(f"KEGG returned no payload for {url}")
        if not isinstance(payload, str):
            raise KeggParseError(f"KEGG returned a non-text payload for {url}")

        text = payload.strip()
        if not text:
            raise KeggNotFoundError(f"KEGG returned an empty payload for {url}")
        if text.upper().startswith("ERROR"):
            raise KeggParseError(f"KEGG returned an error payload for {url}: {text}")
        return payload

    def _request(self, operation: str, *parts: str) -> str:
        url = self._build_url(operation, *parts)
        try:
            payload = self.transport.fetch(url, timeout=self.timeout)
        except KeggError:
            raise
        except Exception as exc:  # pragma: no cover - defensive normalization
            raise KeggError(f"KEGG transport failed for {url}: {exc}") from exc
        return self._normalize_payload(payload, url)

    def info(self, database: str) -> str:
        return self._request("info", database)

    def list(self, database: str, organism: str | None = None) -> str:
        parts = [database]
        if organism:
            parts.append(organism)
        return self._request("list", *parts)

    def find(self, database: str, query: str, option: str | None = None) -> str:
        parts = [database, query]
        if option:
            parts.append(option)
        return self._request("find", *parts)

    def get(self, entry_ids: str | Sequence[str], option: str | None = None) -> str:
        if isinstance(entry_ids, str):
            parts = [entry_ids]
        else:
            normalized = [str(entry_id).strip() for entry_id in entry_ids if str(entry_id).strip()]
            if not normalized:
                raise KeggError("KEGG get() requires at least one entry id")
            parts = ["+".join(normalized)]
        if option:
            parts.append(option)
        return self._request("get", *parts)

    def conv(self, target: str, source: str) -> str:
        return self._request("conv", target, source)

    def link(self, target: str, source: str) -> str:
        return self._request("link", target, source)

    def ddi(self, entry_id: str) -> str:
        return self._request("ddi", entry_id)
