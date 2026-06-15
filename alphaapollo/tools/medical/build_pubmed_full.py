# Copyright 2026 TMLR Group
# Apache License 2.0
"""build_pubmed_full.py: Build full PubMed ~20M abstract index (bm25s + IndexIVFPQ).

Downloads NCBI MEDLINE baseline XML from FTP, parses with pubmed_parser,
encodes with PubMedBERT, builds bm25s memory-mapped BM25 + FAISS IndexIVFPQ.

Output directory layout:
    {output_dir}/med_search_full/
    ├── bm25s/              -- bm25s serialized index (mmap at query time)
    ├── docs.pkl            -- List[Dict] of {pmid, title, abstract}
    ├── faiss.index         -- IndexIVFPQ (nlist=4096, m=64, 8 bits)
    └── embeddings_meta.pkl -- {"model_name": "NeuML/pubmedbert-base-embeddings"}

Usage:
    python alphaapollo/tools/medical/build_pubmed_full.py \\
        --output_dir data/medical/indexes \\
        --ftp_cache_dir /tmp/pubmed_xml \\
        --batch_size 256
"""
from __future__ import annotations

import argparse
import ftplib
import logging
import os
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
FTP_HOST = "ftp.ncbi.nlm.nih.gov"
FTP_BASELINE_DIR = "/pubmed/baseline/"
DEFAULT_NLIST = 4096
DEFAULT_PQ_M = 64
PQ_NBITS = 8
DIM = 768
NPROBE = 64
TRAIN_SAMPLE_SIZE = 1_000_000


# ---------------------------------------------------------------------------
# Download
# ---------------------------------------------------------------------------


def download_pubmed_xmls(ftp_cache_dir: str) -> List[str]:
    """Connect to NCBI FTP, download all pubmed*.xml.gz files to ftp_cache_dir.

    Skips files that already exist locally with the same size as on the FTP
    server (resume-friendly).

    Args:
        ftp_cache_dir: Local directory to store downloaded .xml.gz files.

    Returns:
        Sorted list of local file paths for all downloaded .xml.gz files.
    """
    cache_dir = Path(ftp_cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    LOG.info(f"Connecting to FTP: {FTP_HOST}")
    ftp = ftplib.FTP(FTP_HOST)
    ftp.login()  # anonymous login
    ftp.cwd(FTP_BASELINE_DIR)

    # List all files in baseline directory
    entries = []
    ftp.retrlines("LIST", entries.append)

    xml_files: List[str] = []
    for entry in entries:
        parts = entry.split()
        if not parts:
            continue
        filename = parts[-1]
        if filename.startswith("pubmed") and filename.endswith(".xml.gz"):
            xml_files.append(filename)

    xml_files.sort()
    total = len(xml_files)
    LOG.info(f"Found {total} pubmed*.xml.gz files in {FTP_BASELINE_DIR}")

    local_paths: List[str] = []
    for i, filename in enumerate(xml_files, 1):
        local_path = cache_dir / filename

        # Check if already downloaded with same size
        if local_path.exists():
            try:
                remote_size = ftp.size(filename)
                if remote_size is not None and local_path.stat().st_size == remote_size:
                    LOG.info(f"Skip (already exists): {filename} ({i}/{total})")
                    local_paths.append(str(local_path))
                    continue
            except Exception:
                pass  # Can't determine remote size — re-download

        LOG.info(f"Downloading {i}/{total}: {filename}")
        with open(local_path, "wb") as f:
            ftp.retrbinary(f"RETR {filename}", f.write)
        local_paths.append(str(local_path))

    ftp.quit()
    LOG.info(f"Download complete: {len(local_paths)} files in {cache_dir}")
    return sorted(local_paths)


# ---------------------------------------------------------------------------
# Parse
# ---------------------------------------------------------------------------


def parse_pubmed_xmls(xml_paths: List[str]) -> List[Dict[str, str]]:
    """Parse a list of PubMed MEDLINE XML.gz files and return flat doc list.

    Uses pubmed_parser.parse_medline_xml for each file. Records with empty
    abstracts are skipped (Pitfall 4 from RESEARCH.md).

    Args:
        xml_paths: List of local paths to pubmed*.xml.gz files.

    Returns:
        Flat list of dicts: [{"pmid": str, "title": str, "abstract": str}, ...]
    """
    try:
        import pubmed_parser
    except ImportError as e:
        raise ImportError(
            "pubmed_parser is required. Install with: pip install pubmed_parser"
        ) from e

    all_docs: List[Dict[str, str]] = []
    for xml_path in xml_paths:
        filename = os.path.basename(xml_path)
        try:
            articles = pubmed_parser.parse_medline_xml(xml_path)
        except Exception as exc:
            LOG.warning(f"Failed to parse {filename}: {exc}")
            continue

        n_total = len(articles)
        kept = []
        for article in articles:
            abstract = article.get("abstract", "") or ""
            if not abstract.strip():
                continue
            kept.append(
                {
                    "pmid": str(article.get("pmid", "")),
                    "title": str(article.get("title", "")),
                    "abstract": abstract,
                }
            )

        n_kept = len(kept)
        n_skip = n_total - n_kept
        LOG.info(
            f"Parsed {filename}: {n_kept}/{n_total} records (skipped {n_skip} no-abstract)"
        )
        all_docs.extend(kept)

    LOG.info(f"Total documents after parsing: {len(all_docs)}")
    return all_docs


# ---------------------------------------------------------------------------
# BM25 index
# ---------------------------------------------------------------------------


def build_bm25s_index(docs: List[Dict[str, str]], output_dir: Path) -> None:
    """Build bm25s memory-mapped BM25 index from docs and save to output_dir/bm25s/.

    Args:
        docs: List of dicts with 'title' and 'abstract' keys.
        output_dir: Directory where the bm25s/ subdirectory will be created.
    """
    try:
        import bm25s
    except ImportError as e:
        raise ImportError(
            "bm25s is required. Install with: pip install bm25s"
        ) from e

    texts = [f"{d['title']} {d['abstract']}" for d in docs]
    LOG.info(f"Tokenizing {len(texts)} documents for bm25s...")
    tokenized = bm25s.tokenize(texts)

    retriever = bm25s.BM25()
    retriever.index(tokenized)

    bm25s_dir = str(output_dir / "bm25s")
    retriever.save(bm25s_dir)
    LOG.info(f"bm25s index saved to {bm25s_dir}")


# ---------------------------------------------------------------------------
# Dense encoding
# ---------------------------------------------------------------------------


def encode_embeddings(docs: List[Dict[str, str]], batch_size: int = 256) -> np.ndarray:
    """Encode document texts with PubMedBERT sentence-transformers model.

    Encodes in chunks of 50K docs to avoid OOM on large corpora.

    Args:
        docs: List of dicts with 'title' and 'abstract' keys.
        batch_size: Encoding batch size passed to SentenceTransformer.encode().

    Returns:
        Float32 array of shape (N, 768) with L2-normalized embeddings.
    """
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as e:
        raise ImportError(
            "sentence-transformers is required. Install with: pip install sentence-transformers"
        ) from e

    texts = [f"{d['title']} {d['abstract']}" for d in docs]
    model = SentenceTransformer(EMBED_MODEL)

    chunk_size = 50_000
    chunks: List[np.ndarray] = []
    for i in range(0, len(texts), chunk_size):
        chunk_texts = texts[i : i + chunk_size]
        LOG.info(f"Encoded {i}/{len(docs)} documents")
        chunk_emb = model.encode(
            chunk_texts,
            normalize_embeddings=True,
            batch_size=batch_size,
            show_progress_bar=False,
        )
        chunks.append(chunk_emb.astype(np.float32))

    if not chunks:
        return np.zeros((0, DIM), dtype=np.float32)

    embeddings = np.vstack(chunks)
    LOG.info(f"Encoded {len(docs)}/{len(docs)} documents — shape {embeddings.shape}")
    return embeddings


# ---------------------------------------------------------------------------
# FAISS IndexIVFPQ
# ---------------------------------------------------------------------------


def build_faiss_ivfpq(
    embeddings: np.ndarray,
    output_dir: Path,
    nlist: int = DEFAULT_NLIST,
    pq_m: int = DEFAULT_PQ_M,
) -> None:
    """Build and save a FAISS IndexIVFPQ dense index.

    Trains on a random sample of up to TRAIN_SAMPLE_SIZE vectors, then adds
    all embeddings in batches of 100K.

    Args:
        embeddings: Float32 array of shape (N, DIM).
        output_dir: Directory where faiss.index will be written.
        nlist: Number of IVF centroids (default 4096).
        pq_m: Number of PQ sub-quantizers (default 64).
    """
    try:
        import faiss
    except ImportError as e:
        raise ImportError(
            "faiss is required. Install with: pip install faiss-cpu"
        ) from e

    n = len(embeddings)
    LOG.info(f"Building IndexIVFPQ (nlist={nlist}, m={pq_m}, bits={PQ_NBITS}) for {n} vectors")

    quantizer = faiss.IndexFlatIP(DIM)
    index = faiss.IndexIVFPQ(quantizer, DIM, nlist, pq_m, PQ_NBITS)

    # Sample training vectors
    train_size = min(TRAIN_SAMPLE_SIZE, n)
    if train_size < n:
        rng = np.random.default_rng(42)
        idx = rng.choice(n, size=train_size, replace=False)
        train_vectors = np.ascontiguousarray(embeddings[idx])
    else:
        train_vectors = np.ascontiguousarray(embeddings)

    LOG.info(f"Training IndexIVFPQ on {train_size} vectors...")
    index.train(train_vectors)
    LOG.info("Training complete")

    # Add all vectors in batches of 100K
    batch_size = 100_000
    for start in range(0, n, batch_size):
        batch = np.ascontiguousarray(embeddings[start : start + batch_size])
        index.add(batch)
        LOG.info(f"Added {min(start + batch_size, n)}/{n} vectors to index")

    index_path = str(output_dir / "faiss.index")
    faiss.write_index(index, index_path)
    LOG.info(f"faiss.index written to {index_path} (ntotal={index.ntotal})")


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------


def build_pubmed_full(
    output_dir: str,
    ftp_cache_dir: str,
    batch_size: int = 256,
    nlist: int = DEFAULT_NLIST,
    pq_m: int = DEFAULT_PQ_M,
) -> None:
    """End-to-end PubMed full index build: download -> parse -> bm25s -> encode -> FAISS.

    Writes all output to {output_dir}/med_search_full/:
      - bm25s/              -- bm25s serialized BM25 index
      - docs.pkl            -- List[Dict] of {pmid, title, abstract}
      - faiss.index         -- IndexIVFPQ
      - embeddings_meta.pkl -- {"model_name": EMBED_MODEL}

    Args:
        output_dir: Root output directory (e.g., "data/medical/indexes").
        ftp_cache_dir: Local cache for NCBI FTP .xml.gz files (e.g., "/tmp/pubmed_xml").
        batch_size: SentenceTransformer encoding batch size.
        nlist: FAISS IVF centroid count.
        pq_m: FAISS PQ sub-quantizer count.
    """
    t0 = time.time()
    out = Path(output_dir) / "med_search_full"
    out.mkdir(parents=True, exist_ok=True)

    LOG.info("=== Step 1: Download NCBI FTP XML files ===")
    xml_paths = download_pubmed_xmls(ftp_cache_dir)

    LOG.info("=== Step 2: Parse XML files ===")
    docs = parse_pubmed_xmls(xml_paths)

    LOG.info("=== Step 3: Save docs.pkl ===")
    with open(out / "docs.pkl", "wb") as f:
        pickle.dump(docs, f)
    LOG.info(f"docs.pkl written ({len(docs)} records)")

    LOG.info("=== Step 4: Build bm25s index ===")
    build_bm25s_index(docs, out)

    LOG.info("=== Step 5: Encode embeddings ===")
    embeddings = encode_embeddings(docs, batch_size=batch_size)

    LOG.info("=== Step 6: Build FAISS IndexIVFPQ ===")
    build_faiss_ivfpq(embeddings, out, nlist=nlist, pq_m=pq_m)

    LOG.info("=== Step 7: Write embeddings_meta.pkl ===")
    with open(out / "embeddings_meta.pkl", "wb") as f:
        pickle.dump({"model_name": EMBED_MODEL}, f)

    elapsed = time.time() - t0
    LOG.info(
        f"=== Build complete: {len(docs)} docs in {elapsed / 3600:.2f}h ==="
    )
    LOG.info(f"Output: {out}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> None:
    """CLI entry point for build_pubmed_full."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    parser = argparse.ArgumentParser(
        description="Build full PubMed ~20M abstract index (bm25s + IndexIVFPQ).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--output_dir",
        default="data/medical/indexes",
        help="Root output directory; index files written to output_dir/med_search_full/",
    )
    parser.add_argument(
        "--ftp_cache_dir",
        default="/tmp/pubmed_xml",
        help="Local cache directory for NCBI FTP .xml.gz files",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=256,
        help="SentenceTransformer encoding batch size (adjust for GPU memory)",
    )
    parser.add_argument(
        "--nlist",
        type=int,
        default=DEFAULT_NLIST,
        help="FAISS IVF centroid count (nlist=4096 recommended for 20M docs)",
    )
    parser.add_argument(
        "--pq_m",
        type=int,
        default=DEFAULT_PQ_M,
        help="FAISS PQ sub-quantizer count (pq_m=64 for 768-dim, must divide DIM)",
    )
    args = parser.parse_args()

    build_pubmed_full(
        output_dir=args.output_dir,
        ftp_cache_dir=args.ftp_cache_dir,
        batch_size=args.batch_size,
        nlist=args.nlist,
        pq_m=args.pq_m,
    )


if __name__ == "__main__":
    main()
