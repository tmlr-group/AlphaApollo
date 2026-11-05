"""Tests for the Ensembl locus projection used by the BIO examples.basic.replay."""

from examples.bio.gene_loci import _project_gene


def test_project_gene_uses_the_canonical_transcript_and_real_exon_positions() -> None:
    record = {
        "assembly_name": "GRCh38",
        "seq_region_name": "5",
        "start": 100,
        "end": 900,
        "strand": -1,
        "id": "ENSG1",
        "canonical_transcript": "ENST2.4",
        "Transcript": [
            {
                "id": "ENST1",
                "start": 100,
                "end": 300,
                "Exon": [{"start": 100, "end": 120}],
            },
            {
                "id": "ENST2",
                "start": 200,
                "end": 800,
                "Exon": [
                    {"start": 700, "end": 800},
                    {"start": 200, "end": 260},
                ],
            },
        ],
    }

    locus = _project_gene("WDR54", record)

    assert locus is not None
    assert locus["transcript_id"] == "ENST2"
    assert locus["strand"] == -1
    assert locus["exons"] == [
        {"start": 200, "end": 260},
        {"start": 700, "end": 800},
    ]
