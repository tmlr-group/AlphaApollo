# Copyright 2026 TMLR Group
# Apache License 2.0
"""build_medical_index.py: Build BM25 + FAISS index for medical retrieval tools.

Reads a JSONL corpus, encodes all documents with sentence-transformers,
builds a FAISS IndexFlatIP (cosine similarity for normalized vectors),
and serializes the bm25s index. Produces the index directory layout
expected by MedicalRetriever.

Output directory layout:
    {output_dir}/{tool}/
    ├── faiss.index          — FAISS IndexFlatIP
    ├── bm25s/               — bm25s serialized index (mmap-compatible subdir)
    ├── docs.pkl             — List[Dict] document store
    └── embeddings_meta.pkl  — {"model_name": str}

Usage::

    # Build med_search index from sample PubMed data:
    python alphaapollo/tools/medical/build_medical_index.py \\
        --tool med_search \\
        --data data/medical/sample_pubmed.jsonl \\
        --output_dir data/medical/indexes

    # Build guideline_search index from StatPearls data:
    python alphaapollo/tools/medical/build_medical_index.py \\
        --tool guideline_search \\
        --data data/medical/sample_statpearls.jsonl \\
        --output_dir data/medical/indexes
"""
from __future__ import annotations

import argparse
import json
import logging
import pickle
from pathlib import Path
from typing import List, Dict, Any

LOG = logging.getLogger(__name__)

EMBED_MODEL = "NeuML/pubmedbert-base-embeddings"
SUPPORTED_TOOLS = ["med_search", "guideline_search"]


def _get_text(doc: Dict[str, Any], tool: str) -> str:
    """Extract the text to index from a document, based on the tool type.

    Args:
        doc: A single record from the JSONL corpus.
        tool: "med_search" (PubMed) or "guideline_search" (StatPearls).

    Returns:
        Concatenated text string for BM25 tokenization and dense encoding.
    """
    if tool == "med_search":
        title = doc.get("title", "")
        abstract = doc.get("abstract", "")
        return f"{title} {abstract}".strip()
    elif tool == "guideline_search":
        disease = doc.get("disease", "")
        criteria = doc.get("criteria", "")
        treatment = doc.get("treatment", "")
        return f"{disease} {criteria} {treatment}".strip()
    else:
        # Fallback: join all string values
        return " ".join(str(v) for v in doc.values() if isinstance(v, str))


def build_index(tool: str, data_path: str, output_dir: str) -> None:
    """Build BM25 + FAISS index from a JSONL corpus file.

    Args:
        tool: Tool name — "med_search" or "guideline_search".
        data_path: Path to the input JSONL file (one JSON object per line).
        output_dir: Root output directory; index files go in output_dir/tool/.

    Raises:
        ValueError: If tool is not in SUPPORTED_TOOLS.
        FileNotFoundError: If data_path does not exist.
        ImportError: If faiss, bm25s, or sentence_transformers are not installed.
    """
    if tool not in SUPPORTED_TOOLS:
        raise ValueError(f"Unsupported tool: {tool!r}. Must be one of {SUPPORTED_TOOLS}")

    data_file = Path(data_path)
    if not data_file.exists():
        raise FileNotFoundError(f"Data file not found: {data_file}")

    try:
        import bm25s
        import numpy as np
        import faiss
        from sentence_transformers import SentenceTransformer
    except ImportError as e:
        raise ImportError(
            f"build_medical_index requires faiss-cpu, bm25s, and sentence-transformers. "
            f"Install with: pip install faiss-cpu bm25s sentence-transformers. "
            f"Original error: {e}"
        ) from e

    # Load documents
    LOG.info(f"Loading corpus from: {data_file}")
    docs: List[Dict[str, Any]] = []
    with open(data_file, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                docs.append(json.loads(line))
    LOG.info(f"Loaded {len(docs)} documents")

    if not docs:
        raise ValueError(f"No documents found in {data_file}")

    # Extract text for each document
    texts = [_get_text(doc, tool) for doc in docs]

    # Build bm25s index
    tokenized = bm25s.tokenize(texts)
    bm25_retriever = bm25s.BM25()
    bm25_retriever.index(tokenized)

    # Build FAISS flat index (IndexFlatIP = cosine similarity for normalized vectors)
    LOG.info(f"Encoding {len(docs)} documents with {EMBED_MODEL}...")
    model = SentenceTransformer(EMBED_MODEL)
    embeddings = model.encode(
        texts,
        normalize_embeddings=True,
        show_progress_bar=len(docs) > 100,
        batch_size=32,
    )
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings.astype(np.float32))
    LOG.info(f"FAISS index built: {index.ntotal} vectors, dim={dim}")

    # Write output files
    out_dir = Path(output_dir) / tool
    out_dir.mkdir(parents=True, exist_ok=True)

    # Save bm25s index to bm25s/ subdir
    bm25_retriever.save(str(out_dir / "bm25s"))
    LOG.info(f"Wrote bm25s/ index to {out_dir}")

    # Save docs as plain list (replaces bm25_corpus.pkl)
    pickle.dump(docs, open(out_dir / "docs.pkl", "wb"))
    LOG.info(f"Wrote docs.pkl to {out_dir}")

    faiss.write_index(index, str(out_dir / "faiss.index"))
    LOG.info(f"Wrote faiss.index to {out_dir}")

    with open(out_dir / "embeddings_meta.pkl", "wb") as f:
        pickle.dump({"model_name": EMBED_MODEL}, f)
    LOG.info(f"Wrote embeddings_meta.pkl to {out_dir}")

    LOG.info(f"Index build complete: {out_dir}")


def main() -> None:
    """CLI entry point."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    parser = argparse.ArgumentParser(
        description="Build BM25 + FAISS index for medical retrieval tools.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--tool",
        required=True,
        choices=SUPPORTED_TOOLS,
        help="Target tool: med_search (PubMed corpus) or guideline_search (StatPearls corpus)",
    )
    parser.add_argument(
        "--data",
        required=True,
        help="Path to input JSONL file (one JSON object per line)",
    )
    parser.add_argument(
        "--output_dir",
        default="data/medical/indexes",
        help="Root output directory; index files written to output_dir/{tool}/",
    )
    args = parser.parse_args()
    build_index(tool=args.tool, data_path=args.data, output_dir=args.output_dir)


if __name__ == "__main__":
    main()
