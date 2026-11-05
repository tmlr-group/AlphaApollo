"""Explain HPA expression categories and locations beside the observed values."""

from __future__ import annotations

# Category meanings follow HPA's expression classification, without release-specific thresholds.
_SPECIFICITY = {
    "Low tissue specificity": (
        "Detected RNA does not meet HPA tissue-enriched, group-enriched "
        "or tissue-enhanced criteria."
    ),
    "Low cell type specificity": (
        "Detected RNA does not meet HPA cell-type-enriched, group-enriched "
        "or cell-type-enhanced criteria."
    ),
    "Low cancer specificity": (
        "Detected RNA does not meet HPA cancer-type-enriched, group-enriched "
        "or cancer-type-enhanced criteria in the profiled cell lines."
    ),
    "Tissue enriched": (
        "RNA expression is enriched in one tissue relative to the other profiled tissues."
    ),
    "Tissue enhanced": (
        "RNA expression is elevated in one or more tissues relative to the profiled tissue average."
    ),
    "Cell type enriched": (
        "RNA expression is enriched in one profiled cell type relative to the other cell types."
    ),
    "Cell type enhanced": (
        "RNA expression is elevated in one or more cell types "
        "relative to the profiled cell-type average."
    ),
    "Cancer enriched": (
        "RNA expression is enriched in one profiled cancer type relative to the other cancer types."
    ),
    "Cancer enhanced": (
        "RNA expression is elevated in one or more cancer types "
        "relative to the profiled cancer-type average."
    ),
    "Group enriched": (
        "RNA expression is enriched in a group of profiled tissues or cell types "
        "relative to the remaining groups."
    ),
    "Not detected": "RNA expression is below the detection threshold in the profiled samples.",
}
_LOCATIONS = {
    "Nucleoplasm": (
        "The interior of the cell nucleus containing chromatin and soluble nuclear components."
    ),
    "Vesicles": (
        "Membrane-enclosed intracellular compartments involved in storing "
        "or transporting molecules."
    ),
    "Cytosol": "The intracellular fluid outside membrane-enclosed organelles.",
    "Mitochondria": "Organelles involved in energy metabolism and other cellular processes.",
    "Plasma membrane": "The membrane forming the cell boundary.",
    "Endoplasmic reticulum": (
        "A membrane network involved in protein processing and lipid synthesis."
    ),
    "Golgi apparatus": (
        "A membrane compartment involved in modifying and sorting proteins and lipids."
    ),
    "Nucleoli": "Nuclear compartments involved in ribosomal RNA production and ribosome assembly.",
}


def interpret_hpa(row: dict) -> dict:
    """Explain observed labels and retain unknown terms and missing quantities."""
    specificity = []
    for field in (
        "RNA tissue specificity",
        "RNA single cell type specificity",
        "RNA cell line specificity",
    ):
        if field in row:
            label = row[field]
            specificity.append(
                {
                    "field": field,
                    "label": label,
                    "meaning": _SPECIFICITY.get(label),
                }
            )
    return {
        "specificity": specificity,
        "specificity_definition_url": "https://www.proteinatlas.org/humanproteome/tissue/tissue+specific",
        "locations": [
            {"label": label, "meaning": _LOCATIONS.get(label)}
            for label in (row.get("Subcellular location") or [])
        ],
        "location_definition_url": "https://www.proteinatlas.org/humanproteome/subcellular",
        "measurement_notes": {
            "specificity": "Specificity describes relative expression across profiled samples.",
            "nTPM": "Normalized transcripts per million, an RNA abundance measure.",
            "nCPM": "Normalized counts per million, an RNA abundance measure.",
            "null": "The provider did not report a value for this selected field.",
            "location": "These locations summarize HPA observations in its profiled cell lines.",
        },
    }
