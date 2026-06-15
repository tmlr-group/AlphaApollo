"""Typed KEGG record models."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "KeggRecord",
    "KeggPathwayRecord",
    "KeggGeneRecord",
    "KeggKoRecord",
    "KeggModuleRecord",
    "KeggDrugTargetRecord",
]


@dataclass
class KeggRecord:
    """Common record envelope for KEGG responses."""

    entry_id: str
    raw_text: str = ""
    record_type: str = "record"
    name: str = ""
    description: str = ""
    aliases: tuple[str, ...] = ()
    attributes: dict[str, Any] = field(default_factory=dict)


@dataclass
class KeggPathwayRecord(KeggRecord):
    """Typed record for a KEGG pathway entry."""

    record_type: str = "pathway"
    pathway_id: str = ""
    organism: str = ""
    gene_ids: tuple[str, ...] = ()
    ko_ids: tuple[str, ...] = ()


@dataclass
class KeggGeneRecord(KeggRecord):
    """Typed record for a KEGG gene entry."""

    record_type: str = "gene"
    gene_symbol: str = ""
    organism: str = ""
    ko_id: str = ""
    pathway_ids: tuple[str, ...] = ()
    orthology_ids: tuple[str, ...] = ()


@dataclass
class KeggKoRecord(KeggRecord):
    """Typed record for a KEGG KO entry."""

    record_type: str = "ko"
    ko_id: str = ""
    definition: str = ""
    pathway_ids: tuple[str, ...] = ()


@dataclass
class KeggModuleRecord(KeggRecord):
    """Typed record for a KEGG module entry."""

    record_type: str = "module"
    module_id: str = ""
    definition: str = ""
    ko_ids: tuple[str, ...] = ()


@dataclass
class KeggDrugTargetRecord(KeggRecord):
    """Typed record for a KEGG drug-target entry."""

    record_type: str = "drug_target"
    drug_id: str = ""
    target_id: str = ""
    target_name: str = ""
    interaction_type: str = ""
    evidence: tuple[str, ...] = ()
