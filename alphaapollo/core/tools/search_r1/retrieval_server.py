#!/usr/bin/env python
"""Multi-worker retrieval server for Search-R1-style RL.

Supports two launch modes:

1. Multi-worker (fast):
    export RETRIEVAL_INDEX_PATH=/path/to/e5_Flat.index
    export RETRIEVAL_CORPUS_PATH=/path/to/wiki-18.jsonl
    export RETRIEVAL_MODEL=intfloat/e5-base-v2
    export RETRIEVAL_DEVICE=cuda:0
    uvicorn retrieval_server:app --host 0.0.0.0 --port 9017 --workers 4 \
        --app-dir /data3/hangfan

2. Legacy single-worker (argparse, backward compatible):
    python retrieval_server.py --index_path ... --corpus_path ... --port 9017
"""
from __future__ import annotations

import argparse
import json
import logging
import os
from typing import List

import faiss
import numpy as np
import torch
import torch.nn.functional as F
import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel
from transformers import AutoModel, AutoTokenizer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] [pid=%(process)d] %(message)s",
)
logger = logging.getLogger("retrieval_server")

# ----- globals populated by startup event -----
INDEX: faiss.Index | None = None
CORPUS: list[dict] | None = None
TOKENIZER = None
ENCODER = None
DEVICE: str = "cpu"
USE_FP16: bool = True
ENCODE_BATCH: int = 64
MAX_QUERY_LEN: int = 256


class RetrieveRequest(BaseModel):
    queries: List[str]
    topk: int = 3
    return_scores: bool = True


def load_corpus(corpus_path: str) -> list[dict]:
    logger.info(f"Loading corpus from {corpus_path} ...")
    corpus: list[dict] = []
    with open(corpus_path, "r", encoding="utf-8") as f:
        for line in f:
            corpus.append(json.loads(line))
    logger.info(f"Loaded {len(corpus):,} passages")
    return corpus


def load_index(index_path: str) -> faiss.Index:
    logger.info(f"Loading FAISS index from {index_path} ...")
    index = faiss.read_index(index_path)
    logger.info(f"FAISS index loaded: ntotal={index.ntotal:,}, d={index.d}")
    return index


def load_encoder(model_name: str, device: str, use_fp16: bool):
    logger.info(f"Loading encoder {model_name} on {device} (fp16={use_fp16}) ...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device).eval()
    if use_fp16 and device.startswith("cuda"):
        model = model.half()
    return tokenizer, model


def average_pool(last_hidden: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
    last_hidden = last_hidden.masked_fill(~attn_mask[..., None].bool(), 0.0)
    return last_hidden.sum(dim=1) / attn_mask.sum(dim=1)[..., None]


@torch.inference_mode()
def encode_queries(queries: List[str]) -> np.ndarray:
    all_embs: list[np.ndarray] = []
    for start in range(0, len(queries), ENCODE_BATCH):
        batch_texts = [f"query: {q}" for q in queries[start : start + ENCODE_BATCH]]
        batch = TOKENIZER(
            batch_texts,
            max_length=MAX_QUERY_LEN,
            padding=True,
            truncation=True,
            return_tensors="pt",
        ).to(DEVICE)
        out = ENCODER(**batch)
        embs = average_pool(out.last_hidden_state, batch["attention_mask"])
        embs = F.normalize(embs, p=2, dim=-1)
        all_embs.append(embs.float().cpu().numpy())
    return np.concatenate(all_embs, axis=0).astype(np.float32)


app = FastAPI()


@app.on_event("startup")
def _load_resources() -> None:
    """Runs once per worker process on startup (including main in legacy mode)."""
    global INDEX, CORPUS, TOKENIZER, ENCODER, DEVICE, USE_FP16, ENCODE_BATCH
    if INDEX is not None:
        return  # already loaded (legacy main() pre-loaded)

    index_path = os.environ.get("RETRIEVAL_INDEX_PATH")
    corpus_path = os.environ.get("RETRIEVAL_CORPUS_PATH")
    if not index_path or not corpus_path:
        raise RuntimeError(
            "Set RETRIEVAL_INDEX_PATH and RETRIEVAL_CORPUS_PATH env vars, "
            "or launch via legacy `python retrieval_server.py --index_path ...`."
        )

    DEVICE = os.environ.get("RETRIEVAL_DEVICE", "cuda:0")
    if not torch.cuda.is_available():
        DEVICE = "cpu"
    USE_FP16 = os.environ.get("RETRIEVAL_FP16", "1") != "0"
    ENCODE_BATCH = int(os.environ.get("RETRIEVAL_ENCODE_BATCH", "64"))
    model_name = os.environ.get("RETRIEVAL_MODEL", "intfloat/e5-base-v2")

    # Limit FAISS threads per worker so N workers don't all grab all CPU cores.
    # Default: let FAISS pick sensibly given the worker count.
    faiss_threads_env = os.environ.get("RETRIEVAL_FAISS_THREADS")
    if faiss_threads_env:
        faiss.omp_set_num_threads(int(faiss_threads_env))
        logger.info(f"FAISS omp_num_threads set to {faiss_threads_env}")

    logger.info(f"Startup: device={DEVICE}, fp16={USE_FP16}, batch={ENCODE_BATCH}")
    CORPUS = load_corpus(corpus_path)
    INDEX = load_index(index_path)
    if INDEX.ntotal != len(CORPUS):
        logger.warning(
            f"Index/corpus size mismatch: index={INDEX.ntotal:,}, corpus={len(CORPUS):,}."
        )
    TOKENIZER, ENCODER = load_encoder(model_name, DEVICE, USE_FP16)
    logger.info("Startup complete.")


@app.get("/health")
def health():
    return {
        "status": "ok" if INDEX is not None else "loading",
        "ntotal": INDEX.ntotal if INDEX is not None else 0,
        "device": DEVICE,
    }


@app.post("/retrieve")
def retrieve(req: RetrieveRequest):
    if not req.queries:
        return {"result": []}
    q_embs = encode_queries(req.queries)
    scores, ids = INDEX.search(q_embs, req.topk)

    results: list[list[dict]] = []
    for q_idx in range(len(req.queries)):
        q_out: list[dict] = []
        for rank in range(req.topk):
            doc_id = int(ids[q_idx][rank])
            if doc_id < 0 or doc_id >= len(CORPUS):
                continue
            doc = CORPUS[doc_id]
            entry = {
                "document": {
                    "id": doc.get("id", str(doc_id)),
                    "contents": doc["contents"],
                }
            }
            if req.return_scores:
                entry["score"] = float(scores[q_idx][rank])
            q_out.append(entry)
        results.append(q_out)
    return {"result": results}


def main():
    """Legacy single-worker entry point: python retrieval_server.py --index_path ..."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--index_path", required=True)
    parser.add_argument("--corpus_path", required=True)
    parser.add_argument("--retriever_model", default="intfloat/e5-base-v2")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--no_fp16", action="store_true")
    parser.add_argument("--encode_batch", type=int, default=64)
    args = parser.parse_args()

    # Bridge argparse -> env vars so startup event uses them
    os.environ.setdefault("RETRIEVAL_INDEX_PATH", args.index_path)
    os.environ.setdefault("RETRIEVAL_CORPUS_PATH", args.corpus_path)
    os.environ.setdefault("RETRIEVAL_MODEL", args.retriever_model)
    os.environ.setdefault("RETRIEVAL_DEVICE", args.device)
    os.environ.setdefault("RETRIEVAL_FP16", "0" if args.no_fp16 else "1")
    os.environ.setdefault("RETRIEVAL_ENCODE_BATCH", str(args.encode_batch))

    _load_resources()  # load synchronously before uvicorn.run

    logger.info(f"Starting retrieval server on {args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
