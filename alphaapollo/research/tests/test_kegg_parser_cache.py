"""Offline tests for KEGG parsing, cache, and symbol resolution helpers."""
from __future__ import annotations

from dataclasses import asdict

import pytest

from alphaapollo.core.tools.kegg.cache import FileSystemKeggCache, build_cache_key
from alphaapollo.core.tools.kegg.parser import (
    parse_drug_target_section,
    parse_gene_section,
    parse_kegg_record,
    parse_link_table,
)
from alphaapollo.core.tools.kegg.resolver import KeggSymbolResolver


def test_parse_kegg_record_preserves_raw_text_and_normalizes_pathway_fields():
    """Parser should keep the raw payload and expose normalized pathway fields."""
    raw_text = (
        "ENTRY       hsa04110                      Pathway\n"
        "NAME        Cell cycle - Homo sapiens (human)\n"
        "GENE        7157  TP53; tumor protein p53 [Homo sapiens (human)]\n"
        "            1026  CDK2; cyclin dependent kinase 2 [Homo sapiens (human)]\n"
        "KO          K04501  TP53\n"
        "            K06631  CDK2\n"
        "///\n"
    )

    record = parse_kegg_record(raw_text)

    assert record.raw_text == raw_text
    assert record.entry_id == "hsa04110"
    assert record.record_type == "pathway"
    assert record.pathway_id == "hsa04110"
    assert record.organism == "hsa"
    assert record.name == "Cell cycle"
    assert record.gene_ids == ("7157", "1026")
    assert record.ko_ids == ("K04501", "K06631")


def test_parse_gene_section_distinguishes_raw_line_and_normalized_fields():
    """GENE sections should be parsed into structured entries without losing the source text."""
    section = (
        "GENE        7157  TP53; tumor protein p53 [Homo sapiens (human)]\n"
        "            1026  CDK2; cyclin dependent kinase 2 [Homo sapiens (human)]\n"
    )

    genes = parse_gene_section(section)

    assert len(genes) == 2
    assert genes[0]["gene_id"] == "7157"
    assert genes[0]["symbol"] == "TP53"
    assert genes[0]["raw_line"].startswith("7157  TP53")
    assert genes[1]["gene_id"] == "1026"
    assert genes[1]["symbol"] == "CDK2"


def test_parse_link_table_returns_tabular_pairs():
    """Link-table payloads should become deterministic source/target tuples."""
    payload = "hsa:7157\tpath:hsa04110\nhsa:7157\tpath:hsa04115\n"

    pairs = parse_link_table(payload)

    assert pairs == [("hsa:7157", "path:hsa04110"), ("hsa:7157", "path:hsa04115")]


def test_parse_drug_target_section_preserves_target_metadata():
    """Drug-target sections should normalize targets while keeping evidence text."""
    section = (
        "DRUG_TARGET  D00001  EGFR  epidermal growth factor receptor  inhibitor\n"
        "             PMID:12345678  curated evidence\n"
    )

    records = parse_drug_target_section(section)

    assert len(records) == 1
    record = records[0]
    assert record.drug_id == "D00001"
    assert record.target_id == "EGFR"
    assert record.target_name == "epidermal growth factor receptor"
    assert record.interaction_type == "inhibitor"
    assert record.evidence == ("PMID:12345678  curated evidence",)


def test_build_cache_key_is_deterministic_and_operation_scoped():
    """Cache keys should change when the operation or arguments change."""
    key_a = build_cache_key("get", ("hsa04110",), option=None)
    key_b = build_cache_key("get", ("hsa04110",), option=None)
    key_c = build_cache_key("link", ("pathway", "hsa"), option=None)

    assert key_a == key_b
    assert key_a != key_c
    assert "get" in key_a


def test_filesystem_cache_round_trip_keeps_raw_and_parsed_separate(tmp_path):
    """Raw payloads and parsed records should round-trip through separate stores."""
    cache = FileSystemKeggCache(root=tmp_path)
    raw_payload = "ENTRY       hsa04110                      Pathway\nNAME        Cell cycle\n///\n"
    parsed_record = parse_kegg_record(raw_payload)

    cache.set_raw("get", ("hsa04110",), raw_payload)
    cache.set_parsed("get", ("hsa04110",), parsed_record)

    assert cache.get_raw("get", ("hsa04110",)) == raw_payload
    reloaded = cache.get_parsed("get", ("hsa04110",))
    assert asdict(reloaded) == asdict(parsed_record)
    assert cache.get_raw_key("get", ("hsa04110",)) != cache.get_parsed_key("get", ("hsa04110",))


def test_symbol_resolution_reports_candidates_and_ranked_choice():
    """Ambiguous gene symbols should return all candidates plus a ranked selection."""

    class FakeClient:
        def find(self, database: str, query: str, option: str | None = None) -> str:
            assert database == "genes"
            assert query == "EGFR"
            assert option == "hsa"
            return (
                "hsa:1956\tEGFR; epidermal growth factor receptor\n"
                "hsa:4060\tEGFRL3; EGFR-like 3\n"
            )

    resolver = KeggSymbolResolver(client=FakeClient(), organism="hsa")
    resolution = resolver.resolve_gene_symbol("EGFR")

    assert resolution.query == "EGFR"
    assert resolution.organism == "hsa"
    assert [candidate.symbol for candidate in resolution.candidates] == ["EGFR", "EGFRL3"]
    assert resolution.selected is not None
    assert resolution.selected.symbol == "EGFR"
    assert resolution.selected.rank == 1

