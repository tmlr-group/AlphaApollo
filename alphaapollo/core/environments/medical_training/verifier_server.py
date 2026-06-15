"""FastAPI server wrapping FreedomIntelligence/medical_o1_verifier_3B.

Serves a binary correctness classifier for medical QA evaluation.
Replaces the 7B vLLM judge for OE answer scoring.

Usage:
    CUDA_VISIBLE_DEVICES=4 python3 -m alphaapollo.core.environments.medical_training.verifier_server \
        --model_path /data0/models/hub/models--FreedomIntelligence--medical_o1_verifier_3B/snapshots/c285f67f186cebb61d70950af1576dc2d52e4cba \
        --port 8002

API:
    POST /score
        Body: {"model_response": str, "ground_truth": str}
        Returns: {"score": 1.0 or 0.0}

    GET /health
        Returns: {"status": "ok"}
"""
from __future__ import annotations

import argparse
import logging
import torch
import torch.nn.functional as F

import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForSequenceClassification

LOG = logging.getLogger(__name__)

app = FastAPI()

_tokenizer = None
_model = None

TEMPLATE = (
    "<Model Response>\n{model_response}\n</Model Response>\n\n"
    "<Reference Answer>\n{ground_truth}\n</Reference Answer>\n\n"
    "Your task is to evaluate the model response by comparing it to the reference answer. "
    "If the model response is correct and aligns with the reference answer, output \"True\". "
    "If it is incorrect, output \"False\". {eos_token}"
)


class ScoreRequest(BaseModel):
    model_response: str
    ground_truth: str


class ScoreResponse(BaseModel):
    score: float
    prob_correct: float


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/score", response_model=ScoreResponse)
def score(req: ScoreRequest):
    text = TEMPLATE.format(
        model_response=req.model_response,
        ground_truth=req.ground_truth,
        eos_token=_tokenizer.eos_token,
    )
    inputs = _tokenizer(
        [text],
        return_tensors="pt",
        truncation=True,
        max_length=2048,
    ).to(_model.device)

    with torch.no_grad():
        logits = _model(**inputs).logits

    prob_correct = F.softmax(logits, dim=-1)[0, 1].item()
    return ScoreResponse(score=1.0 if prob_correct > 0.5 else 0.0, prob_correct=prob_correct)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--port", type=int, default=8002)
    parser.add_argument("--host", default="0.0.0.0")
    args = parser.parse_args()

    global _tokenizer, _model
    LOG.info(f"Loading tokenizer from {args.model_path}")
    _tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    LOG.info(f"Loading model from {args.model_path}")
    _model = AutoModelForSequenceClassification.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        num_labels=2,
    )
    _model.eval()
    LOG.info(f"Verifier server ready on port {args.port}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
