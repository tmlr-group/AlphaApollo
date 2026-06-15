# Copyright 2026 TMLR Group
# Apache License 2.0
"""MedicalRetriever: in-process BM25 + dense hybrid retrieval.

Shared retrieval class used by both med_search (PubMed corpus) and
guideline_search (StatPearls corpus). Each tool instantiates its own
MedicalRetriever against its respective knowledge base.

Index directory layout (created by build_*_full.py or build_medical_index_v2.py):
    {index_dir}/bm25s/             -- bm25s serialized index (mmap at load)
    {index_dir}/docs.pkl           -- List[Dict] document store
    {index_dir}/faiss.index        -- FAISS index (IndexFlatIP or IndexIVFPQ)
    {index_dir}/embeddings_meta.pkl -- {"model_name": str}
"""
from __future__ import annotations

import pickle
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional

LOG = logging.getLogger(__name__)


class MedicalRetriever:
    """Hybrid BM25 + dense retriever backed by a pre-built FAISS + bm25s index.

    Args:
        index_path: Path to directory containing bm25s/, docs.pkl, faiss.index,
            and embeddings_meta.pkl (produced by build_medical_index_v2.py or
            build_pubmed_full.py / build_drugbank_full.py / build_statpearls_full.py).

    Raises:
        FileNotFoundError: If index_path or required files do not exist.
        ImportError: If faiss-cpu, bm25s, or sentence-transformers are not installed.
    """

    def __init__(self, index_path: str) -> None:
        try:
            import bm25s
            import faiss
            import numpy as np
            from sentence_transformers import SentenceTransformer
        except ImportError as e:
            raise ImportError(
                f"MedicalRetriever requires faiss-cpu, bm25s, and sentence-transformers. "
                f"Install with: pip install faiss-cpu bm25s sentence-transformers. "
                f"Original error: {e}"
            ) from e

        index_dir = Path(index_path)
        if not index_dir.exists():
            raise FileNotFoundError(f"Index directory not found: {index_dir}")

        # Validate bm25s subdirectory exists (new format)
        bm25s_dir = index_dir / "bm25s"
        if not bm25s_dir.exists():
            raise FileNotFoundError(
                f"bm25s/ subdirectory not found in {index_dir}. "
                f"Index was built with old format (rank_bm25). "
                f"Rebuild with build_pubmed_full.py or build_medical_index_v2.py."
            )

        # Load docs (replaces data["docs"] from bm25_corpus.pkl)
        docs_path = index_dir / "docs.pkl"
        if not docs_path.exists():
            raise FileNotFoundError(f"docs.pkl not found in {index_dir}")
        with open(docs_path, "rb") as f:
            self._docs: List[Dict[str, Any]] = pickle.load(f)

        # Load bm25s with memory-mapping
        self._bm25 = bm25s.BM25.load(str(bm25s_dir), mmap=True)
        self._bm25s = bm25s  # keep module ref for tokenize() in query()

        # Load FAISS index (works for both IndexFlatIP and IndexIVFPQ)
        faiss_path = index_dir / "faiss.index"
        if not faiss_path.exists():
            raise FileNotFoundError(f"faiss.index not found in {index_dir}")
        self._faiss_index = faiss.read_index(str(faiss_path))

        # CRITICAL: Set nprobe for IVF indexes (resets to 1 after read_index)
        if hasattr(self._faiss_index, 'nprobe'):
            self._faiss_index.nprobe = 64
            LOG.info(f"Set FAISS nprobe=64 (IVF index detected)")

        # Load embedding model name and initialize model ONCE
        meta_path = index_dir / "embeddings_meta.pkl"
        if not meta_path.exists():
            raise FileNotFoundError(f"embeddings_meta.pkl not found in {index_dir}")
        with open(meta_path, "rb") as f:
            meta = pickle.load(f)
        model_name: str = meta["model_name"]

        # CRITICAL: Load model once here, NOT inside query() — loading per query
        # takes ~2 seconds per call and makes RL training unusably slow.
        LOG.info(f"Loading sentence-transformers model: {model_name}")
        self._model = SentenceTransformer(model_name)
        self._np = np

        LOG.info(
            f"MedicalRetriever initialized: {len(self._docs)} docs, "
            f"FAISS index size={self._faiss_index.ntotal}"
        )

    def query(self, text: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """Hybrid BM25 + dense retrieval with Reciprocal Rank Fusion (RRF, k=60).

        Args:
            text: Natural language query string. Must be non-empty.
            top_k: Maximum number of results to return (default 5).

        Returns:
            List of up to top_k doc dicts from the corpus, sorted by descending
            RRF score. Each dict contains the original fields from the JSONL corpus
            (e.g., pmid, title, abstract for PubMed records).

        Raises:
            ValueError: If text is empty or whitespace-only.
        """
        if not text or not text.strip():
            raise ValueError("Query must be non-empty")

        np = self._np
        n_docs = len(self._docs)
        if n_docs == 0:
            return []
        actual_k = min(top_k, n_docs)
        # Retrieve more candidates than top_k for better RRF fusion
        candidate_k = min(top_k * 4, n_docs)

        # --- BM25 ranking --- use bm25s integer token IDs
        query_tokens = self._bm25s.tokenize([text])
        token_ids = query_tokens.ids[0] if len(query_tokens.ids) > 0 else []
        if len(token_ids) == 0:
            # Some queries (e.g. punctuation/emoji only) produce empty BM25 tokens.
            # bm25s.get_scores([]) raises IndexError, so we skip BM25 and keep dense retrieval.
            LOG.warning("MedicalRetriever: empty BM25 tokens, falling back to dense-only retrieval")
            bm25_ranked = []
        else:
            bm25_scores = self._bm25.get_scores(token_ids)
            # Get indices of top candidate_k BM25 results (descending score order)
            bm25_ranked = list(
                sorted(range(n_docs), key=lambda i: bm25_scores[i], reverse=True)[:candidate_k]
            )

        # --- Dense ranking ---
        q_vec = self._model.encode([text], normalize_embeddings=True).astype(np.float32)
        # Search for candidate_k nearest neighbors
        _, dense_indices = self._faiss_index.search(q_vec, candidate_k)
        dense_ranked = [int(i) for i in dense_indices[0] if i >= 0]

        # --- Reciprocal Rank Fusion (RRF, k=60) ---
        K = 60
        rrf_scores: Dict[int, float] = {}

        for rank, doc_idx in enumerate(bm25_ranked):
            rrf_scores[doc_idx] = rrf_scores.get(doc_idx, 0.0) + 1.0 / (K + rank + 1)

        for rank, doc_idx in enumerate(dense_ranked):
            rrf_scores[doc_idx] = rrf_scores.get(doc_idx, 0.0) + 1.0 / (K + rank + 1)

        # Sort by descending RRF score and take top_k
        ranked_indices = sorted(rrf_scores.keys(), key=lambda i: rrf_scores[i], reverse=True)
        top_indices = ranked_indices[:actual_k]

        return [self._docs[i] for i in top_indices]
