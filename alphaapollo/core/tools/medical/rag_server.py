"""RAG server for medical tools.

Serves med_search, guideline_search, and drug_kb via HTTP so that env workers
can share a single set of loaded retrievers instead of each loading their own
copy (which costs 2048 × 2 SentenceTransformer instances in-process).

GPU usage: SentenceTransformer embedding model is moved to CUDA when available,
giving GPU-accelerated encoding and reducing CPU load on the TaskRunner.

Endpoints:
    GET  /health
    POST /med_search        {"query": str, "top_k": int}  -> {"results": [...]}
    POST /guideline_search  {"query": str, "top_k": int}  -> {"results": [...]}
    POST /drug_kb           {"query": str}                -> {"text_result": str, "score": int}

Run:
    CUDA_VISIBLE_DEVICES=7 python -m alphaapollo.core.tools.medical.rag_server \
        --med_search_index_path   data/medical/indexes/med_search \
        --guideline_index_path    data/medical/indexes/guideline_search \
        --drug_kb_path            data/medical/sample_drugbank.json \
        --port 8003
"""
from __future__ import annotations

import argparse
import json
import logging
import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional

import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
LOG = logging.getLogger(__name__)

app = FastAPI(title="Medical RAG Server")

# ---------------------------------------------------------------------------
# Global retriever state (loaded once at startup)
# ---------------------------------------------------------------------------
_med_retriever = None
_guideline_retriever = None
_drug_db: Optional[Dict[str, Dict[str, str]]] = None


def _load_retriever(index_path: str):
    """Load a MedicalRetriever with CUDA embedding if available."""
    from alphaapollo.core.tools.medical.retriever import MedicalRetriever
    r = MedicalRetriever(index_path)
    # Move SentenceTransformer to GPU if CUDA is available
    try:
        import torch
        if torch.cuda.is_available():
            r._model = r._model.to("cuda")
            LOG.info(f"SentenceTransformer moved to CUDA for {index_path}")
    except Exception as e:
        LOG.warning(f"Could not move model to CUDA: {e}")
    return r


def load_all(
    med_search_index_path: Optional[str],
    guideline_index_path: Optional[str],
    drug_kb_path: Optional[str],
):
    global _med_retriever, _guideline_retriever, _drug_db

    if med_search_index_path:
        LOG.info(f"Loading med_search retriever from {med_search_index_path}")
        _med_retriever = _load_retriever(med_search_index_path)
        LOG.info("med_search retriever ready")

    if guideline_index_path:
        LOG.info(f"Loading guideline_search retriever from {guideline_index_path}")
        _guideline_retriever = _load_retriever(guideline_index_path)
        LOG.info("guideline_search retriever ready")

    if drug_kb_path:
        LOG.info(f"Loading drug_kb from {drug_kb_path}")
        with open(drug_kb_path, encoding="utf-8") as f:
            _drug_db = json.load(f)
        LOG.info(f"drug_kb ready: {len(_drug_db)} drugs")


# ---------------------------------------------------------------------------
# Request / response schemas
# ---------------------------------------------------------------------------
class QueryRequest(BaseModel):
    query: str
    top_k: int = 5


class DrugRequest(BaseModel):
    query: str


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@app.get("/health")
def health():
    return {
        "status": "ok",
        "med_search": _med_retriever is not None,
        "guideline_search": _guideline_retriever is not None,
        "drug_kb": _drug_db is not None,
    }


@app.post("/med_search")
def med_search(req: QueryRequest):
    if _med_retriever is None:
        raise HTTPException(status_code=503, detail="med_search not loaded")
    if not req.query.strip():
        return {"results": [], "text_result": "No query provided."}
    try:
        results = _med_retriever.query(req.query, top_k=req.top_k)
        return {"results": results}
    except Exception as e:
        LOG.error(f"med_search error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/guideline_search")
def guideline_search(req: QueryRequest):
    if _guideline_retriever is None:
        raise HTTPException(status_code=503, detail="guideline_search not loaded")
    if not req.query.strip():
        return {"results": [], "text_result": "No query provided."}
    try:
        results = _guideline_retriever.query(req.query, top_k=req.top_k)
        return {"results": results}
    except Exception as e:
        LOG.error(f"guideline_search error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/drug_kb")
def drug_kb(req: DrugRequest):
    if _drug_db is None:
        raise HTTPException(status_code=503, detail="drug_kb not loaded")
    query = req.query.strip()
    if not query:
        return {"text_result": "No query provided.", "score": 0}
    entry = _drug_db.get(query) or _drug_db.get(query.title())
    if entry is None:
        return {"text_result": f"Drug '{query}' not found in the knowledge base.", "score": 0}
    text = (
        f"Drug: {query}\n"
        f"Interactions: {entry.get('interactions', 'N/A')}\n"
        f"Indications: {entry.get('indications', 'N/A')}\n"
        f"Contraindications: {entry.get('contraindications', 'N/A')}\n"
        f"Dosage: {entry.get('dosage', 'N/A')}"
    )
    return {"text_result": text, "score": 1}


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Medical RAG HTTP server")
    parser.add_argument("--med_search_index_path", default="")
    parser.add_argument("--guideline_index_path", default="")
    parser.add_argument("--drug_kb_path", default="")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8003)
    args = parser.parse_args()

    load_all(
        med_search_index_path=args.med_search_index_path or None,
        guideline_index_path=args.guideline_index_path or None,
        drug_kb_path=args.drug_kb_path or None,
    )

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
