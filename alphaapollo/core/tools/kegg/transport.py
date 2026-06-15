"""Transport abstraction for KEGG REST requests."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol
from urllib import error, request

from .errors import KeggError

__all__ = ["KeggTransport", "StdlibKeggTransport"]


class KeggTransport(Protocol):
    """Transport contract for fetching KEGG REST URLs."""

    def fetch(self, url: str, timeout: float | None = None) -> str:
        """Return the response body for ``url`` as text."""


@dataclass
class StdlibKeggTransport:
    """Stdlib HTTP transport that fetches KEGG REST responses."""

    timeout: float = 30.0

    def fetch(self, url: str, timeout: float | None = None) -> str:
        timeout_value = self.timeout if timeout is None else timeout
        try:
            with request.urlopen(url, timeout=timeout_value) as response:  # noqa: S310
                payload = response.read()
        except error.HTTPError as exc:
            raise KeggError(f"KEGG request failed with HTTP {exc.code} for {url}") from exc
        except error.URLError as exc:
            raise KeggError(f"KEGG request failed for {url}: {exc.reason}") from exc
        return payload.decode("utf-8")
