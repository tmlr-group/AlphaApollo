# Copyright 2025 Nanyang Technological University (NTU), Singapore
# and the verl-agent team.
# Licensed under the Apache License, Version 2.0.

"""Serve the Search-R1 E5/FAISS retriever used by verl-agent."""

from __future__ import annotations

import argparse
import tarfile
import threading
from pathlib import Path
from typing import Any

import datasets
import faiss
import numpy as np
import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from transformers import AutoModel, AutoTokenizer


class Encoder:
    def __init__(self, model_path: str, device: str, use_fp16: bool):
        self.device = torch.device(device)
        self.model = AutoModel.from_pretrained(model_path, trust_remote_code=True).to(
            self.device
        )
        self.model.eval()
        if use_fp16 and self.device.type == "cuda":
            self.model.half()
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path, use_fast=True, trust_remote_code=True
        )

    @torch.no_grad()
    def encode(self, query: str) -> np.ndarray:
        inputs = self.tokenizer(
            [f"query: {query}"],
            max_length=256,
            padding=True,
            truncation=True,
            return_tensors="pt",
        )
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        output = self.model(**inputs, return_dict=True)
        hidden = output.last_hidden_state.masked_fill(
            ~inputs["attention_mask"][..., None].bool(), 0.0
        )
        embedding = hidden.sum(dim=1) / inputs["attention_mask"].sum(dim=1)[..., None]
        embedding = torch.nn.functional.normalize(embedding, dim=-1)
        return embedding.detach().float().cpu().numpy().astype(np.float32, order="C")


class DenseRetriever:
    def __init__(
        self,
        *,
        index_path: Path,
        corpus_path: Path,
        model_path: str,
        device: str,
        use_fp16: bool,
        faiss_gpu: bool,
        corpus_num_proc: int,
    ):
        self.index = faiss.read_index(str(index_path))
        if faiss_gpu:
            if not hasattr(faiss, "index_cpu_to_all_gpus"):
                raise RuntimeError(
                    "--faiss_gpu requires a GPU-enabled FAISS installation"
                )
            clone_options = faiss.GpuMultipleClonerOptions()
            clone_options.useFloat16 = True
            clone_options.shard = True
            self.index = faiss.index_cpu_to_all_gpus(self.index, co=clone_options)
        self.corpus = datasets.load_dataset(
            "json",
            data_files=str(corpus_path),
            split="train",
            num_proc=corpus_num_proc,
        )
        if self.index.ntotal != len(self.corpus):
            raise ValueError(
                f"Index/corpus size mismatch: index has {self.index.ntotal} vectors "
                f"but corpus has {len(self.corpus)} documents"
            )
        self.encoder = Encoder(model_path, device, use_fp16)
        self._lock = threading.Lock()

    def search(self, query: str, topk: int) -> tuple[list[dict[str, Any]], list[float]]:
        # Transformers and a shared FAISS index are kept behind one lock. This
        # keeps threaded FastAPI requests deterministic and avoids GPU spikes.
        with self._lock:
            embedding = self.encoder.encode(query)
            scores, indices = self.index.search(embedding, k=topk)
        documents = [
            dict(self.corpus[int(index)]) for index in indices[0] if index >= 0
        ]
        return documents, [float(score) for score in scores[0][: len(documents)]]


class QueryRequest(BaseModel):
    query: str = Field(min_length=1)
    topk: int | None = Field(default=None, ge=1)
    return_scores: bool = False


app = FastAPI(title="AlphaApollo Search-R1 retriever")
_retriever: DenseRetriever | None = None
_default_topk = 3


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "ready": _retriever is not None,
        "documents": getattr(getattr(_retriever, "index", None), "ntotal", 0),
    }


@app.post("/retrieve")
def retrieve(request: QueryRequest) -> dict[str, list[list[dict[str, Any]]]]:
    if _retriever is None:
        raise HTTPException(status_code=503, detail="Retriever is still loading")
    documents, scores = _retriever.search(request.query, request.topk or _default_topk)
    if request.return_scores:
        result = [
            {"document": document, "score": score}
            for document, score in zip(documents, scores, strict=False)
        ]
    else:
        result = documents
    return {"result": [result]}


def _existing_regular_file(value: str, label: str) -> Path:
    path = Path(value).expanduser().resolve()
    if not path.is_file():
        raise ValueError(f"{label} does not exist or is not a file: {path}")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Launch the local Search-R1 E5/FAISS retriever"
    )
    parser.add_argument("--index_path", "--index-path", required=True)
    parser.add_argument("--corpus_path", "--corpus-path", required=True)
    parser.add_argument("--topk", type=int, default=3)
    parser.add_argument(
        "--retriever_model", "--retriever-model", default="intfloat/e5-base-v2"
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--use_fp16", "--use-fp16", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--faiss_gpu", "--faiss-gpu", action="store_true")
    parser.add_argument("--corpus_num_proc", "--corpus-num-proc", type=int, default=4)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    index_path = _existing_regular_file(args.index_path, "FAISS index")
    corpus_path = _existing_regular_file(args.corpus_path, "corpus")
    if tarfile.is_tarfile(corpus_path):
        raise ValueError(
            f"Corpus path is a tar archive, not JSONL: {corpus_path}. "
            "Extract wiki_dump.jsonl first; see docs/guides/environments/search.md."
        )
    if args.topk < 1:
        parser.error("--topk must be at least 1")
    if args.corpus_num_proc < 1:
        parser.error("--corpus-num-proc must be at least 1")

    global _default_topk, _retriever
    _default_topk = args.topk
    _retriever = DenseRetriever(
        index_path=index_path,
        corpus_path=corpus_path,
        model_path=args.retriever_model,
        device=args.device,
        use_fp16=args.use_fp16,
        faiss_gpu=args.faiss_gpu,
        corpus_num_proc=args.corpus_num_proc,
    )
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
