# Copyright 2026 TMLR Group
# Apache License 2.0
"""build_drugbank_full.py: Build full drug knowledge base index from OpenFDA drug labels.

Downloads all ~256K drug label records from OpenFDA bulk download API,
maps to {drug_name, indications, interactions, contraindications, dosage} schema,
builds bm25s + FAISS IndexFlatIP index.

Output directory layout:
    {output_dir}/drug_kb_full/
    ├── bm25s/              -- bm25s serialized index
    ├── docs.pkl            -- List[Dict] with drug_name, indications, interactions, contraindications, dosage
    ├── faiss.index         -- IndexFlatIP (768-dim, PubMedBERT)
    └── embeddings_meta.pkl -- {"model_name": "NeuML/pubmedbert-base-embeddings"}

Usage:
    python alphaapollo/tools/medical/build_drugbank_full.py \\
        --output_dir data/medical/indexes \\
        --cache_dir /tmp/openfda_cache \\
        --batch_size 256
"""
from __future__ import annotations

import argparse
import io
import json
import logging
import pickle
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Dict, List

import numpy as np

LOG = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

EMBED_MODEL = "NeuML/pubmedbert-base-embeddings"
MANIFEST_URL = "https://api.fda.gov/download.json"
DIM = 768


# ---------------------------------------------------------------------------
# Download
# ---------------------------------------------------------------------------


def download_openfda_labels(cache_dir: str) -> List[Dict]:
    """Download all OpenFDA drug label records from the bulk download API.

    Fetches the manifest from api.fda.gov/download.json, iterates over all
    zip partitions under results.drug.label.partitions, downloads each zip,
    extracts JSON, and returns a flat list of raw OpenFDA record dicts.

    Args:
        cache_dir: Local directory for caching downloaded zip files. Existing
            files of the same name are reused without re-downloading.

    Returns:
        Flat list of all raw OpenFDA label record dicts.
    """
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)

    LOG.info(f"Fetching OpenFDA manifest from {MANIFEST_URL}")
    with urllib.request.urlopen(MANIFEST_URL) as resp:
        manifest = json.loads(resp.read())

    partitions = manifest["results"]["drug"]["label"]["partitions"]
    total = len(partitions)
    LOG.info(f"Found {total} OpenFDA drug label partitions")

    all_records: List[Dict] = []

    for i, part in enumerate(partitions, 1):
        url = part["file"]
        filename = url.split("/")[-1]
        local_path = cache / filename

        if not local_path.exists():
            LOG.info(f"Downloading partition {i}/{total}: {filename}")
            with urllib.request.urlopen(url) as resp:
                data = resp.read()
            with open(local_path, "wb") as f:
                f.write(data)
        else:
            LOG.info(f"Using cached partition {i}/{total}: {filename}")
            with open(local_path, "rb") as f:
                data = f.read()

        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            fname = zf.namelist()[0]
            records = json.loads(zf.read(fname))["results"]

        LOG.info(f"Downloaded partition {i}/{total}: {len(records)} records")
        all_records.extend(records)

    LOG.info(f"Total raw records from OpenFDA: {len(all_records)}")
    return all_records


# ---------------------------------------------------------------------------
# Parse and map
# ---------------------------------------------------------------------------


def parse_openfda_records(raw_records: List[Dict]) -> List[Dict]:
    """Map raw OpenFDA records to drug_kb schema.

    For each record:
    - Extracts drug name from openfda.generic_name (preferred) or brand_name.
    - Skips records with no usable drug name (Pitfall 5).
    - Maps OpenFDA fields to {drug_name, indications, interactions,
      contraindications, dosage}.
    - Deduplicates by drug_name (keep first occurrence).

    Args:
        raw_records: List of raw OpenFDA label record dicts.

    Returns:
        Deduplicated list of dicts with drug_name, indications, interactions,
        contraindications, dosage keys.
    """
    result: List[Dict] = []
    seen_names: set = set()
    n_skip = 0
    n_dedup = 0

    for rec in raw_records:
        openfda = rec.get("openfda", {})
        generic = openfda.get("generic_name", [])
        brand = openfda.get("brand_name", [])

        # Prefer generic_name; fall back to brand_name
        drug_name = (generic[0] if generic else (brand[0] if brand else "")).strip().title()

        if not drug_name:
            n_skip += 1
            continue

        if drug_name in seen_names:
            n_dedup += 1
            continue

        seen_names.add(drug_name)
        result.append(
            {
                "drug_name": drug_name,
                "indications": " ".join(rec.get("indications_and_usage", [])),
                "interactions": " ".join(rec.get("drug_interactions", [])),
                "contraindications": " ".join(rec.get("contraindications", [])),
                "dosage": " ".join(rec.get("dosage_and_administration", [])),
            }
        )

    LOG.info(
        f"Parsed {len(result)}/{len(raw_records)} records "
        f"({n_skip} skipped, {n_dedup} deduplicated)"
    )
    return result


# ---------------------------------------------------------------------------
# Index build
# ---------------------------------------------------------------------------


def build_drug_index(docs: List[Dict], output_dir: Path, batch_size: int = 256) -> None:
    """Build bm25s + FAISS IndexFlatIP index from drug docs.

    Writes bm25s/, docs.pkl, faiss.index, embeddings_meta.pkl under output_dir.

    Args:
        docs: List of dicts with drug_name, indications, interactions,
            contraindications, dosage keys.
        output_dir: Directory where index artifacts are written.
        batch_size: SentenceTransformer encoding batch size.
    """
    try:
        import bm25s
    except ImportError as e:
        raise ImportError("bm25s is required. Install with: pip install bm25s") from e

    try:
        import faiss
    except ImportError as e:
        raise ImportError("faiss is required. Install with: pip install faiss-cpu") from e

    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as e:
        raise ImportError(
            "sentence-transformers is required. Install with: pip install sentence-transformers"
        ) from e

    output_dir.mkdir(parents=True, exist_ok=True)

    # --- BM25 ---
    texts = [
        f"{d['drug_name']} {d['indications']} {d['interactions']} "
        f"{d['contraindications']} {d['dosage']}"
        for d in docs
    ]
    LOG.info(f"Tokenizing {len(texts)} drug records for bm25s...")
    tokenized = bm25s.tokenize(texts)
    ret = bm25s.BM25()
    ret.index(tokenized)
    bm25s_dir = str(output_dir / "bm25s")
    ret.save(bm25s_dir)
    LOG.info(f"bm25s index saved to {bm25s_dir}")

    # --- Encode with PubMedBERT ---
    LOG.info(f"Encoding {len(docs)} drug records with {EMBED_MODEL} (batch_size={batch_size})...")
    model = SentenceTransformer(EMBED_MODEL)
    embeddings = model.encode(
        texts,
        normalize_embeddings=True,
        batch_size=batch_size,
        show_progress_bar=False,
    )
    embeddings = np.array(embeddings, dtype=np.float32)

    # --- FAISS IndexFlatIP (small corpus, no PQ needed) ---
    index = faiss.IndexFlatIP(DIM)
    index.add(embeddings)
    faiss.write_index(index, str(output_dir / "faiss.index"))
    LOG.info(f"faiss.index written (ntotal={index.ntotal})")

    # --- docs.pkl ---
    with open(output_dir / "docs.pkl", "wb") as f:
        pickle.dump(docs, f)
    LOG.info(f"docs.pkl written ({len(docs)} records)")

    # --- embeddings_meta.pkl ---
    with open(output_dir / "embeddings_meta.pkl", "wb") as f:
        pickle.dump({"model_name": EMBED_MODEL}, f)
    LOG.info("embeddings_meta.pkl written")


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------


def build_drugbank_full(
    output_dir: str,
    cache_dir: str,
    batch_size: int = 256,
) -> None:
    """End-to-end DrugBank/OpenFDA full index build: download -> parse -> index.

    Writes all output to {output_dir}/drug_kb_full/:
      - bm25s/              -- bm25s serialized BM25 index
      - docs.pkl            -- List[Dict] with drug_name, indications, etc.
      - faiss.index         -- IndexFlatIP (768-dim)
      - embeddings_meta.pkl -- {"model_name": EMBED_MODEL}

    Args:
        output_dir: Root output directory (e.g., "data/medical/indexes").
        cache_dir: Local cache directory for downloaded OpenFDA zip files.
        batch_size: SentenceTransformer encoding batch size.
    """
    t0 = time.time()
    out = Path(output_dir) / "drug_kb_full"
    out.mkdir(parents=True, exist_ok=True)

    LOG.info("=== Step 1: Download OpenFDA drug labels ===")
    raw_records = download_openfda_labels(cache_dir)

    LOG.info("=== Step 2: Parse and map records ===")
    docs = parse_openfda_records(raw_records)

    LOG.info("=== Step 3: Build bm25s + IndexFlatIP ===")
    build_drug_index(docs, out, batch_size=batch_size)

    elapsed = time.time() - t0
    LOG.info(f"=== Build complete: {len(docs)} drug records in {elapsed / 60:.1f} min ===")
    LOG.info(f"Output: {out}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> None:
    """CLI entry point for build_drugbank_full."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    parser = argparse.ArgumentParser(
        description="Build full DrugBank/OpenFDA drug knowledge base index (bm25s + IndexFlatIP).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--output_dir",
        default="data/medical/indexes",
        help="Root output directory; index files written to output_dir/drug_kb_full/",
    )
    parser.add_argument(
        "--cache_dir",
        default="/tmp/openfda_cache",
        help="Local cache directory for downloaded OpenFDA zip partitions",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=256,
        help="SentenceTransformer encoding batch size (adjust for GPU memory)",
    )
    args = parser.parse_args()

    build_drugbank_full(
        output_dir=args.output_dir,
        cache_dir=args.cache_dir,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()
