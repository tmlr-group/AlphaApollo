# Copyright 2026 TMLR Group
# Apache License 2.0
"""Medical synonym alias table for answer verification.

Provides bidirectional case-insensitive mapping between medical term aliases
and their canonical names. Used by the Phase 3 answer verifier to match
semantically equivalent medical terms (e.g., 'paracetamol' <-> 'acetaminophen').

Usage::

    from alphaapollo.data.medical_alias import MedicalAliasTable

    table = MedicalAliasTable("data/medical/alias_table.json")
    table.resolve("Paracetamol")           # -> "Acetaminophen"
    table.is_equivalent("Tylenol", "APAP") # -> True
"""

from __future__ import annotations

import json
from typing import Dict, List, Optional


class MedicalAliasTable:
    """Bidirectional case-insensitive medical synonym lookup table.

    Loads a JSON file with structure::

        {
            "CanonicalName": ["alias1", "alias2", ...],
            ...
        }

    and builds a reverse mapping from every alias (including the canonical name
    itself) to the canonical name. All lookups are case-insensitive.
    """

    def __init__(self, path: str) -> None:
        """Load and index the alias table from a JSON file.

        Args:
            path: Path to alias_table.json
        """
        with open(path, encoding="utf-8") as f:
            data: Dict[str, List[str]] = json.load(f)

        self._canonical: Dict[str, str] = {}   # lowercase term -> canonical name
        self._aliases: Dict[str, List[str]] = data

        for canonical, aliases in data.items():
            # canonical name maps to itself
            self._canonical[canonical.lower()] = canonical
            for alias in aliases:
                self._canonical[alias.lower()] = canonical

    def resolve(self, term: str) -> Optional[str]:
        """Return the canonical name for a given term, or None if not found.

        Args:
            term: Any medical term (alias or canonical), case-insensitive.

        Returns:
            Canonical name string, or None if term not in the table.
        """
        return self._canonical.get(term.lower())

    def is_equivalent(self, a: str, b: str) -> bool:
        """Return True if both terms resolve to the same canonical name.

        Args:
            a: First term (case-insensitive)
            b: Second term (case-insensitive)

        Returns:
            True if both map to the same canonical name, False otherwise
            (including if either term is not found in the table).
        """
        ca = self.resolve(a)
        cb = self.resolve(b)
        return ca is not None and ca == cb
