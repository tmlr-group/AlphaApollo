"""KGML pathway parsing helpers."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
from xml.etree import ElementTree as ET

__all__ = [
    "KgmlPathway",
    "KgmlEntry",
    "KgmlRelation",
    "KgmlSubtype",
    "KgmlReaction",
    "KgmlComponent",
    "parse_kgml",
    "parse_kgml_entries",
    "parse_kgml_relations",
    "parse_kgml_reactions",
]


@dataclass(frozen=True)
class KgmlComponent:
    """Member entry reference within a KGML group entry."""

    id: str


@dataclass(frozen=True)
class KgmlSubtype:
    """Typed subtype annotation on a KGML relation."""

    name: str
    value: str = ""


@dataclass
class KgmlEntry:
    """Explicit KGML entry model preserving raw metadata and membership."""

    id: str
    name: str = ""
    type: str = ""
    link: str = ""
    reaction: str = ""
    graphics: tuple[dict[str, str], ...] = ()
    components: tuple[KgmlComponent, ...] = ()
    attributes: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class KgmlRelation:
    """Directed KGML relation between two entries."""

    entry1: str
    entry2: str
    type: str = ""
    subtypes: tuple[KgmlSubtype, ...] = ()


@dataclass(frozen=True)
class KgmlReaction:
    """KGML reaction metadata with substrate/product membership."""

    id: str
    name: str = ""
    type: str = ""
    substrates: tuple[str, ...] = ()
    products: tuple[str, ...] = ()


@dataclass
class KgmlPathway:
    """KGML pathway envelope containing raw source and structured children."""

    name: str = ""
    org: str = ""
    number: str = ""
    title: str = ""
    image: str = ""
    link: str = ""
    raw_xml: str = ""
    entries: tuple[KgmlEntry, ...] = ()
    relations: tuple[KgmlRelation, ...] = ()
    reactions: tuple[KgmlReaction, ...] = ()
    attributes: dict[str, Any] = field(default_factory=dict)


def _normalize_text(value: str | None) -> str:
    return value.strip() if value else ""


def _as_tuple(value: list[Any]) -> tuple[Any, ...]:
    return tuple(value)


def _parse_graphics(entry_element: ET.Element) -> tuple[dict[str, str], ...]:
    graphics: list[dict[str, str]] = []
    for graphics_element in entry_element.findall("graphics"):
        graphics.append({key: value for key, value in graphics_element.attrib.items()})
    return _as_tuple(graphics)


def _parse_components(entry_element: ET.Element) -> tuple[KgmlComponent, ...]:
    return tuple(KgmlComponent(id=_normalize_text(component.get("id"))) for component in entry_element.findall("component") if _normalize_text(component.get("id")))


def parse_kgml_entries(root: ET.Element) -> tuple[KgmlEntry, ...]:
    """Parse KGML entry elements into typed dataclasses."""
    entries: list[KgmlEntry] = []
    for entry_element in root.findall("entry"):
        entry_id = _normalize_text(entry_element.get("id"))
        if not entry_id:
            continue
        entries.append(
            KgmlEntry(
                id=entry_id,
                name=_normalize_text(entry_element.get("name")),
                type=_normalize_text(entry_element.get("type")),
                link=_normalize_text(entry_element.get("link")),
                reaction=_normalize_text(entry_element.get("reaction")),
                graphics=_parse_graphics(entry_element),
                components=_parse_components(entry_element),
                attributes={key: value for key, value in entry_element.attrib.items()},
            )
        )
    return tuple(entries)


def parse_kgml_relations(root: ET.Element) -> tuple[KgmlRelation, ...]:
    """Parse KGML relation elements into typed dataclasses."""
    relations: list[KgmlRelation] = []
    for relation_element in root.findall("relation"):
        entry1 = _normalize_text(relation_element.get("entry1"))
        entry2 = _normalize_text(relation_element.get("entry2"))
        if not entry1 or not entry2:
            continue
        subtypes: list[KgmlSubtype] = []
        for subtype_element in relation_element.findall("subtype"):
            subtype_name = _normalize_text(subtype_element.get("name"))
            if not subtype_name:
                continue
            subtypes.append(
                KgmlSubtype(
                    name=subtype_name,
                    value=_normalize_text(subtype_element.get("value")),
                )
            )
        relations.append(
            KgmlRelation(
                entry1=entry1,
                entry2=entry2,
                type=_normalize_text(relation_element.get("type")),
                subtypes=tuple(subtypes),
            )
        )
    return tuple(relations)


def parse_kgml_reactions(root: ET.Element) -> tuple[KgmlReaction, ...]:
    """Parse KGML reaction elements into typed dataclasses."""
    reactions: list[KgmlReaction] = []
    for reaction_element in root.findall("reaction"):
        reaction_id = _normalize_text(reaction_element.get("id"))
        if not reaction_id:
            continue
        substrates = tuple(
            _normalize_text(substrate.get("id"))
            for substrate in reaction_element.findall("substrate")
            if _normalize_text(substrate.get("id"))
        )
        products = tuple(
            _normalize_text(product.get("id"))
            for product in reaction_element.findall("product")
            if _normalize_text(product.get("id"))
        )
        reactions.append(
            KgmlReaction(
                id=reaction_id,
                name=_normalize_text(reaction_element.get("name")),
                type=_normalize_text(reaction_element.get("type")),
                substrates=substrates,
                products=products,
            )
        )
    return tuple(reactions)


def parse_kgml(xml_text: str) -> KgmlPathway:
    """Parse KGML XML into a typed, audit-friendly pathway envelope."""
    root = ET.fromstring(xml_text)
    if root.tag != "pathway":
        raise ValueError(f"Expected KGML pathway root, got {root.tag!r}")

    entries = parse_kgml_entries(root)
    relations = parse_kgml_relations(root)
    reactions = parse_kgml_reactions(root)
    pathway = KgmlPathway(
        name=_normalize_text(root.get("name")),
        org=_normalize_text(root.get("org")),
        number=_normalize_text(root.get("number")),
        title=_normalize_text(root.get("title")),
        image=_normalize_text(root.get("image")),
        link=_normalize_text(root.get("link")),
        raw_xml=xml_text,
        entries=entries,
        relations=relations,
        reactions=reactions,
        attributes={key: value for key, value in root.attrib.items()},
    )
    return pathway
