"""Transport seams for optional live biology provider requests."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol
from urllib import error, request

__all__ = ["BioTransport", "StdlibBioTransport"]


class BioTransport(Protocol):
    """Transport contract for fetching biology provider responses as text."""

    def fetch_text(self, url: str, timeout: float | None = None) -> str:
        """Return the response body for ``url`` as decoded UTF-8 text."""


@dataclass
class StdlibBioTransport:
    """Stdlib HTTP transport for explicit live biology provider calls."""

    timeout: float = 30.0

    def fetch_text(self, url: str, timeout: float | None = None) -> str:
        timeout_value = self.timeout if timeout is None else timeout
        try:
            with request.urlopen(url, timeout=timeout_value) as response:  # noqa: S310
                payload = response.read()
        except error.HTTPError as exc:
            raise RuntimeError(f"Biology provider request failed with HTTP {exc.code} for {url}") from exc
        except error.URLError as exc:
            raise RuntimeError(f"Biology provider request failed for {url}: {exc.reason}") from exc
        return payload.decode("utf-8")
