These public TP53 response excerpts were captured on 2026-10-08.

- UniProt: gene_exact:TP53 AND organism_id:9606; only identity, function, location, GeneID and Ensembl fields are retained.
- Reactome: data/query/R-HSA-111448 and data/participants/R-HSA-111448; unrelated query metadata is omitted.
- PubMed: EFetch for 36766853, 27328919 and 33300245; only PMID and Abstract XML elements are retained.
- KEGG: list/pathway/hsa; the complete human pathway name list is retained.

These excerpts exercise provider response parsing. Failure fixtures in tests are constructed.
