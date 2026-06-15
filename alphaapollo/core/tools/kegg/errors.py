"""Domain-specific errors for KEGG access."""
from __future__ import annotations

__all__ = ["KeggError", "KeggNotFoundError", "KeggParseError"]


class KeggError(Exception):
    """Base error for KEGG client and parsing failures."""


class KeggNotFoundError(KeggError):
    """Raised when KEGG returns an empty or missing record."""


class KeggParseError(KeggError):
    """Raised when raw KEGG payloads cannot be normalized into records."""
