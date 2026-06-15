"""Offline tests for KGML parsing and preserved pathway structure."""
from __future__ import annotations

from pathlib import Path
from xml.etree import ElementTree as ET

from alphaapollo.core.tools.kegg.kgml import (
    KgmlComponent,
    KgmlEntry,
    KgmlPathway,
    KgmlReaction,
    KgmlRelation,
    KgmlSubtype,
    parse_kgml,
    parse_kgml_entries,
    parse_kgml_reactions,
    parse_kgml_relations,
)


FIXTURE_DIR = Path(__file__).resolve().parent / "fixtures" / "kgml"


def _read_fixture(name: str) -> str:
    return (FIXTURE_DIR / name).read_text()


def _root(xml_text: str) -> ET.Element:
    return ET.fromstring(xml_text)


def test_parse_kgml_preserves_pathway_metadata_and_raw_source():
    xml_text = _read_fixture("simple_activation.kgml")

    pathway = parse_kgml(xml_text)

    assert isinstance(pathway, KgmlPathway)
    assert pathway.raw_xml == xml_text
    assert pathway.name == "path:hsa04110"
    assert pathway.org == "hsa"
    assert pathway.number == "04110"
    assert pathway.title == "Cell cycle"
    assert pathway.image.endswith("hsa04110.png")
    assert pathway.link == "https://www.kegg.jp/kegg-bin/show_pathway?hsa04110"
    assert len(pathway.entries) == 2
    assert len(pathway.relations) == 1
    assert len(pathway.reactions) == 1


def test_parse_kgml_entries_keep_group_members_and_duplicate_names_explicit():
    xml_text = _read_fixture("group_duplicate.kgml")
    root = _root(xml_text)

    entries = parse_kgml_entries(root)

    assert all(isinstance(entry, KgmlEntry) for entry in entries)
    group = next(entry for entry in entries if entry.type == "group")
    entry = group
    assert entry.id == "10"
    assert entry.name == "hsa:1000 hsa:1001"
    assert entry.components == (
        KgmlComponent(id="11"),
        KgmlComponent(id="12"),
    )
    members = {entry.id: entry for entry in entries if entry.type == "gene"}
    assert members["11"].name == "hsa:1000 TP53"
    assert members["12"].name == "hsa:1000 TP53"
    assert members["11"].id != members["12"].id
    assert members["11"].name == members["12"].name
    assert members["11"].link == "https://www.kegg.jp/dbget-bin/www_bget?hsa:1000"


def test_parse_kgml_relations_and_reactions_preserve_metadata():
    xml_text = _read_fixture("simple_activation.kgml")
    root = _root(xml_text)

    relations = parse_kgml_relations(root)
    reactions = parse_kgml_reactions(root)

    relation = relations[0]
    subtype = relation.subtypes[0]
    assert relation.entry1 == "1"
    assert relation.entry2 == "2"
    assert relation.type == "PPrel"
    assert subtype.name == "activation"
    assert subtype.value == "activate"
    assert relations == (
        KgmlRelation(
            entry1="1",
            entry2="2",
            type="PPrel",
            subtypes=(KgmlSubtype(name="activation", value="activate"),),
        ),
    )
    reaction = reactions[0]
    assert reaction.id == "1"
    assert reaction.name == "rn:R00001"
    assert reaction.type == "reversible"
    assert reaction.substrates == ("1",)
    assert reaction.products == ("2",)
    assert reactions == (
        KgmlReaction(
            id="1",
            name="rn:R00001",
            type="reversible",
            substrates=("1",),
            products=("2",),
        ),
    )
