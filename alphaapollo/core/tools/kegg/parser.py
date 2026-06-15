"""KEGG flat-file parsing helpers."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict
import re
from typing import Any

from .models import (
    KeggDrugTargetRecord,
    KeggGeneRecord,
    KeggKoRecord,
    KeggModuleRecord,
    KeggPathwayRecord,
    KeggRecord,
)

__all__ = [
    "split_kegg_sections",
    "parse_kegg_record",
    "parse_gene_section",
    "parse_link_table",
    "parse_drug_target_section",
]

_HEADER_WIDTH = 12
_SECTION_SPLIT_RE = re.compile(r"\s{2,}")


def _clean_lines(raw_text: str) -> list[str]:
    return [line.rstrip("\n") for line in raw_text.splitlines() if line.strip() and line.strip() != "///"]


def split_kegg_sections(raw_text: str) -> dict[str, str]:
    """Split a KEGG flat-file payload into named sections."""
    sections: dict[str, list[str]] = defaultdict(list)
    current_key = ""

    for line in _clean_lines(raw_text):
        header = line[:_HEADER_WIDTH].strip()
        content = line[_HEADER_WIDTH:].rstrip()
        if header:
            current_key = header
            sections[current_key].append(content.lstrip())
        elif current_key:
            sections[current_key].append(content.lstrip())

    return {key: "\n".join(values).strip() for key, values in sections.items()}


def _parse_entry_header(raw_text: str) -> tuple[str, str]:
    for line in _clean_lines(raw_text):
        if line.startswith("ENTRY"):
            remainder = line[_HEADER_WIDTH:].strip()
            tokens = remainder.split()
            if not tokens:
                return "", ""
            entry_id = tokens[0]
            entry_kind = tokens[-1] if len(tokens) > 1 else ""
            return entry_id, entry_kind
    return "", ""


def _parse_name(raw_name: str) -> tuple[str, tuple[str, ...]]:
    if not raw_name:
        return "", ()
    parts = [part.strip() for part in raw_name.split(";") if part.strip()]
    primary = parts[0] if parts else raw_name.strip()
    aliases = tuple(parts[1:])
    if " - " in primary:
        primary = primary.split(" - ", 1)[0].strip()
    return primary, aliases


def _pathway_organism(entry_id: str) -> str:
    if ":" in entry_id:
        return entry_id.split(":", 1)[0]
    match = re.match(r"([a-z]{3})\d+", entry_id)
    if match:
        return match.group(1)
    return ""


def _parse_gene_line(line: str) -> dict[str, str]:
    raw_line = line.strip()
    content = raw_line
    gene_id = ""
    symbol = ""
    description = ""

    if "  " in content:
        parts = _SECTION_SPLIT_RE.split(content, maxsplit=2)
        if parts:
            gene_id = parts[0].strip()
        if len(parts) > 1:
            symbol_and_rest = parts[1].strip()
            if ";" in symbol_and_rest:
                symbol, description = [part.strip() for part in symbol_and_rest.split(";", 1)]
            else:
                symbol = symbol_and_rest.split()[0] if symbol_and_rest.split() else ""
                description = " ".join(symbol_and_rest.split()[1:]).strip()
        if len(parts) > 2:
            description = parts[2].strip() if description else parts[2].strip()
    else:
        pieces = content.split()
        if pieces:
            gene_id = pieces[0]
            symbol = pieces[1] if len(pieces) > 1 else ""
            description = " ".join(pieces[2:]).strip()

    if not symbol and ";" in content:
        symbol = content.split(";", 1)[0].split(maxsplit=1)[-1].strip()

    return {
        "gene_id": gene_id,
        "symbol": symbol,
        "description": description,
        "raw_line": raw_line,
    }


def parse_gene_section(section_text: str) -> list[dict[str, str]]:
    """Parse a pathway GENE block into structured gene rows."""
    rows: list[dict[str, str]] = []
    for line in _clean_lines(section_text):
        content = line[_HEADER_WIDTH:] if line[:_HEADER_WIDTH].strip() == "GENE" else line
        content = content.strip()
        if not content:
            continue
        rows.append(_parse_gene_line(content))
    return rows


def parse_link_table(payload: str) -> list[tuple[str, str]]:
    """Parse KEGG tabular output into deterministic source/target pairs."""
    rows: list[tuple[str, str]] = []
    for line in payload.splitlines():
        line = line.strip()
        if not line or line == "///":
            continue
        if "\t" not in line:
            continue
        left, right = line.split("\t", 1)
        rows.append((left.strip(), right.strip()))
    return rows


def parse_drug_target_section(section_text: str) -> list[KeggDrugTargetRecord]:
    """Parse a DRUG_TARGET section into typed records."""
    records: list[KeggDrugTargetRecord] = []
    current: KeggDrugTargetRecord | None = None

    for line in _clean_lines(section_text):
        content = line[_HEADER_WIDTH:] if line[:_HEADER_WIDTH].strip() == "DRUG_TARGET" else line
        content = content.strip()
        if not content:
            continue
        parts = _SECTION_SPLIT_RE.split(content)
        if len(parts) >= 4 and not content.lower().startswith("pmid:"):
            if current is not None:
                records.append(current)
            drug_id = parts[0].strip()
            target_id = parts[1].strip()
            target_name = parts[2].strip()
            interaction_type = parts[3].strip()
            current = KeggDrugTargetRecord(
                entry_id=drug_id,
                raw_text=section_text,
                name=target_name,
                drug_id=drug_id,
                target_id=target_id,
                target_name=target_name,
                interaction_type=interaction_type,
                evidence=(),
            )
            continue
        if current is None:
            continue
        current.evidence = tuple((*current.evidence, content))  # type: ignore[misc]

    if current is not None:
        records.append(current)
    return records


def _parse_pathway_record(raw_text: str) -> KeggPathwayRecord:
    entry_id, _ = _parse_entry_header(raw_text)
    sections = split_kegg_sections(raw_text)
    name, aliases = _parse_name(sections.get("NAME", ""))
    gene_rows = parse_gene_section(sections.get("GENE", ""))
    gene_ids = tuple(row["gene_id"] for row in gene_rows if row["gene_id"])
    ko_ids = tuple(
        token.split()[0]
        for token in (
            line.strip()
            for line in sections.get("KO", "").splitlines()
            if line.strip()
        )
        if token
    )
    return KeggPathwayRecord(
        entry_id=entry_id,
        raw_text=raw_text,
        name=name,
        aliases=aliases,
        pathway_id=entry_id,
        organism=_pathway_organism(entry_id),
        gene_ids=gene_ids,
        ko_ids=ko_ids,
        attributes={"sections": sections, "gene_rows": gene_rows},
    )


def _parse_gene_record(raw_text: str) -> KeggGeneRecord:
    entry_id, _ = _parse_entry_header(raw_text)
    sections = split_kegg_sections(raw_text)
    name, aliases = _parse_name(sections.get("NAME", ""))
    gene_symbol = name.split(";")[0].strip()
    pathway_ids = tuple(
        token.split()[0]
        for token in (
            line.strip()
            for line in sections.get("PATHWAY", "").splitlines()
            if line.strip()
        )
        if token
    )
    orthology_ids = tuple(
        token.split()[0]
        for token in (
            line.strip()
            for line in sections.get("ORTHOLOGY", "").splitlines()
            if line.strip()
        )
        if token
    )
    ko_id = orthology_ids[0] if orthology_ids else ""
    organism = entry_id.split(":", 1)[0] if ":" in entry_id else ""
    return KeggGeneRecord(
        entry_id=entry_id,
        raw_text=raw_text,
        name=name,
        aliases=aliases,
        gene_symbol=gene_symbol,
        organism=organism,
        ko_id=ko_id,
        pathway_ids=pathway_ids,
        orthology_ids=orthology_ids,
        attributes={"sections": sections},
    )


def _parse_ko_record(raw_text: str) -> KeggKoRecord:
    entry_id, _ = _parse_entry_header(raw_text)
    sections = split_kegg_sections(raw_text)
    name, aliases = _parse_name(sections.get("NAME", ""))
    definition = sections.get("DEFINITION", "")
    pathway_ids = tuple(
        token.split()[0]
        for token in (
            line.strip()
            for line in sections.get("PATHWAY", "").splitlines()
            if line.strip()
        )
        if token
    )
    return KeggKoRecord(
        entry_id=entry_id,
        raw_text=raw_text,
        name=name,
        aliases=aliases,
        ko_id=entry_id,
        definition=definition,
        pathway_ids=pathway_ids,
        attributes={"sections": sections},
    )


def _parse_module_record(raw_text: str) -> KeggModuleRecord:
    entry_id, _ = _parse_entry_header(raw_text)
    sections = split_kegg_sections(raw_text)
    name, aliases = _parse_name(sections.get("NAME", ""))
    definition = sections.get("DEFINITION", "")
    ko_ids = tuple(
        token.split()[0]
        for token in (
            line.strip()
            for line in sections.get("ORTHOLOGY", "").splitlines()
            if line.strip()
        )
        if token
    )
    return KeggModuleRecord(
        entry_id=entry_id,
        raw_text=raw_text,
        name=name,
        aliases=aliases,
        module_id=entry_id,
        definition=definition,
        ko_ids=ko_ids,
        attributes={"sections": sections},
    )


def _parse_drug_target_record(raw_text: str) -> KeggDrugTargetRecord:
    records = parse_drug_target_section(raw_text)
    if records:
        return records[0]
    return KeggDrugTargetRecord(entry_id="", raw_text=raw_text)


def parse_kegg_record(raw_text: str) -> KeggRecord:
    """Parse a KEGG flat-file entry into a typed record dataclass."""
    entry_id, entry_kind = _parse_entry_header(raw_text)
    sections = split_kegg_sections(raw_text)
    if "DRUG_TARGET" in sections:
        return _parse_drug_target_record(raw_text)

    entry_kind = entry_kind.lower()
    if entry_kind == "pathway":
        return _parse_pathway_record(raw_text)
    if entry_kind == "gene":
        return _parse_gene_record(raw_text)
    if entry_kind == "ko":
        return _parse_ko_record(raw_text)
    if entry_kind == "module":
        return _parse_module_record(raw_text)

    name, aliases = _parse_name(sections.get("NAME", ""))
    return KeggRecord(
        entry_id=entry_id,
        raw_text=raw_text,
        name=name,
        aliases=aliases,
        attributes={"sections": sections, "entry_kind": entry_kind},
    )

