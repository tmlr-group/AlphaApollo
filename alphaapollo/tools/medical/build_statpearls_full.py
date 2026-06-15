# Copyright 2026 TMLR Group
# Apache License 2.0
"""build_statpearls_full.py: Build full StatPearls clinical guideline index.

Downloads ncbi/statpearls from HuggingFace, maps to guideline schema,
builds bm25s + FAISS IndexFlatIP index.

Output directory layout:
    {output_dir}/guideline_search_full/
    ├── bm25s/              -- bm25s serialized index
    ├── docs.pkl            -- List[Dict] with disease/title and text fields
    ├── faiss.index         -- IndexFlatIP (768-dim, PubMedBERT)
    └── embeddings_meta.pkl -- {"model_name": "NeuML/pubmedbert-base-embeddings"}

Usage:
    python alphaapollo/tools/medical/build_statpearls_full.py \\
        --output_dir data/medical/indexes \\
        --batch_size 256
"""
from __future__ import annotations

import argparse
import logging
import pickle
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

LOG = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

EMBED_MODEL = "NeuML/pubmedbert-base-embeddings"
HF_DATASET = "ncbi/statpearls"
DIM = 768


# ---------------------------------------------------------------------------
# Download
# ---------------------------------------------------------------------------


def download_statpearls() -> List[Dict]:
    """Download the StatPearls dataset from HuggingFace.

    Uses datasets.load_dataset("ncbi/statpearls") which handles download
    and local caching transparently.

    Returns:
        List of raw record dicts from the dataset.
    """
    from datasets import load_dataset

    LOG.info(f"Loading HuggingFace dataset: {HF_DATASET}")
    ds = load_dataset(HF_DATASET, trust_remote_code=True)

    # Use 'train' split if available; otherwise use the first available split
    if "train" in ds:
        split = ds["train"]
    else:
        split_name = list(ds.keys())[0]
        LOG.warning(f"No 'train' split found; using '{split_name}'")
        split = ds[split_name]

    records = [dict(row) for row in split]
    LOG.info(f"Downloaded {len(records)} StatPearls articles")
    return records


# ---------------------------------------------------------------------------
# Parse and map
# ---------------------------------------------------------------------------


def map_statpearls_records(raw_records: List[Dict]) -> List[Dict]:
    """Map raw HuggingFace StatPearls records to guideline schema.

    StatPearls HF dataset has 'title' and 'text' fields. We map:
      - title -> disease (article title = disease/condition name)
      - text  -> text (full article text for indexing)

    Records with empty or missing text are skipped.

    Args:
        raw_records: List of raw record dicts from HuggingFace dataset.

    Returns:
        List of dicts with 'disease' and 'text' keys; empty-text records excluded.
    """
    result: List[Dict] = []
    n_skip = 0

    for rec in raw_records:
        text = rec.get("text", "") or ""
        if not text.strip():
            n_skip += 1
            continue

        result.append(
            {
                "disease": rec.get("title", ""),
                "text": text,
            }
        )

    LOG.info(
        f"Mapped {len(result)}/{len(raw_records)} StatPearls records "
        f"({n_skip} skipped for empty text)"
    )
    return result


# ---------------------------------------------------------------------------
# Index build
# ---------------------------------------------------------------------------


def build_guideline_index(docs: List[Dict], output_dir: Path, batch_size: int = 256) -> None:
    """Build bm25s + FAISS IndexFlatIP index from guideline docs.

    Writes bm25s/, docs.pkl, faiss.index, embeddings_meta.pkl under output_dir.

    For BM25: uses full text (no truncation) for maximum recall.
    For embeddings: truncates to 2000 chars per doc to avoid exceeding model
    max sequence length (768 tokens ~ 2000 characters for typical English prose).

    Args:
        docs: List of dicts with 'disease' and 'text' keys.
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

    # --- BM25: full text, no truncation ---
    texts_bm25 = [f"{d['disease']} {d.get('text', '')}" for d in docs]
    LOG.info(f"Tokenizing {len(texts_bm25)} StatPearls docs for bm25s (full text)...")
    tokenized = bm25s.tokenize(texts_bm25)
    ret = bm25s.BM25()
    ret.index(tokenized)
    bm25s_dir = str(output_dir / "bm25s")
    ret.save(bm25s_dir)
    LOG.info(f"bm25s index saved to {bm25s_dir}")

    # --- Embeddings: truncate to 2000 chars ---
    texts_embed = [f"{d['disease']} {d.get('text', '')[:2000]}" for d in docs]
    LOG.info(
        f"Encoding {len(docs)} StatPearls docs with {EMBED_MODEL} "
        f"(batch_size={batch_size}, truncated to 2000 chars)..."
    )
    model = SentenceTransformer(EMBED_MODEL)
    embeddings = model.encode(
        texts_embed,
        normalize_embeddings=True,
        batch_size=batch_size,
        show_progress_bar=False,
    )
    embeddings = np.array(embeddings, dtype=np.float32)

    # --- FAISS IndexFlatIP (small/medium corpus, no PQ needed) ---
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


def build_statpearls_full(
    output_dir: str,
    batch_size: int = 256,
) -> None:
    """End-to-end StatPearls full index build: download -> map -> index.

    Writes all output to {output_dir}/guideline_search_full/:
      - bm25s/              -- bm25s serialized BM25 index
      - docs.pkl            -- List[Dict] with disease and text fields
      - faiss.index         -- IndexFlatIP (768-dim)
      - embeddings_meta.pkl -- {"model_name": EMBED_MODEL}

    Args:
        output_dir: Root output directory (e.g., "data/medical/indexes").
        batch_size: SentenceTransformer encoding batch size.
    """
    t0 = time.time()
    out = Path(output_dir) / "guideline_search_full"
    out.mkdir(parents=True, exist_ok=True)

    LOG.info("=== Step 1: Download StatPearls from HuggingFace ===")
    raw_records = download_statpearls()

    LOG.info("=== Step 2: Map records to guideline schema ===")
    docs = map_statpearls_records(raw_records)

    LOG.info("=== Step 3: Build bm25s + IndexFlatIP ===")
    build_guideline_index(docs, out, batch_size=batch_size)

    elapsed = time.time() - t0
    LOG.info(f"=== Build complete: {len(docs)} guideline records in {elapsed / 60:.1f} min ===")
    LOG.info(f"Output: {out}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> None:
    """CLI entry point for build_statpearls_full."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    parser = argparse.ArgumentParser(
        description="Build full StatPearls clinical guideline index (bm25s + IndexFlatIP).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--output_dir",
        default="data/medical/indexes",
        help="Root output directory; index files written to output_dir/guideline_search_full/",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=256,
        help="SentenceTransformer encoding batch size (adjust for GPU memory)",
    )
    args = parser.parse_args()

    build_statpearls_full(
        output_dir=args.output_dir,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()
