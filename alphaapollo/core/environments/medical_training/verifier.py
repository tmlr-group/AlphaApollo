# Copyright 2026 TMLR Group
# Apache License 2.0
"""MedicalAnswerVerifier: standalone answer scoring for medical RL training.

Supports MCQ letter matching, OE exact match, and optional LLM-as-judge.
Importable without instantiating MedicalTrainingEnv — Phase 4 eval scripts use this directly.

Usage::
    from alphaapollo.core.environments.medical_training.verifier import MedicalAnswerVerifier

    verifier = MedicalAnswerVerifier(fmt="mcq")
    reward = verifier.score("<answer>A</answer>", "A")  # -> 1.0
"""
from __future__ import annotations

import re
import logging
from typing import Optional, Any

LOG = logging.getLogger(__name__)


def _extract_answer_letter(raw_answer: str) -> str:
    """Normalize MCQ answer to uppercase letter. Handles 'B. MI', '(B)', 'b' -> 'B'.
    Copied verbatim from alphaapollo/data_preprocess/prepare_medical_medxpertqa.py.
    """
    if not raw_answer:
        return ""
    raw = raw_answer.strip()
    match = re.match(r'\(?([A-Da-d])\)?[.\s]?', raw)
    if match:
        return match.group(1).upper()
    for ch in raw:
        if ch.upper() in "ABCD":
            return ch.upper()
    return raw.strip().upper()[:1]


def _extract_answer_segment(solution_str: str) -> Optional[str]:
    """Extract content of last <answer>...</answer> tag. Returns None if absent.
    Mirrors extract_answer_segment from qwen_math.py.
    """
    answer_pattern = r"<answer>(.*?)</answer>"
    matches = list(re.finditer(answer_pattern, solution_str, re.DOTALL))
    if len(matches) < 1:
        return None
    return matches[-1].group(1).strip()


class MedicalAnswerVerifier:
    """Score model responses against ground truth for medical QA.

    Args:
        fmt: "mcq" or "open_ended"
        enable_llm_judge: If True, fire HTTP vLLM judge for OE answers that fail exact match
        vllm_cfg: OmegaConf DictConfig with .host, .port, .model for LLM-judge HTTP call
        enable_local_verifier: If True, use medical_o1_verifier_3B HTTP server instead of vLLM judge
        verifier_cfg: OmegaConf DictConfig with .host, .port for the verifier_3B server
    """

    def __init__(
        self,
        fmt: str,
        enable_llm_judge: bool = True,
        vllm_cfg: Optional[Any] = None,
        enable_local_verifier: bool = False,
        verifier_cfg: Optional[Any] = None,
    ) -> None:
        if fmt not in ("mcq", "open_ended"):
            raise ValueError(f"fmt must be 'mcq' or 'open_ended', got {fmt!r}")
        self.fmt = fmt
        self.enable_llm_judge = enable_llm_judge
        self.vllm_cfg = vllm_cfg
        self.enable_local_verifier = enable_local_verifier
        self.verifier_cfg = verifier_cfg

    def score(self, solution_str: str, ground_truth: str) -> float:
        """Score a model response.

        Returns:
            1.0 -- correct answer
            0.0 -- wrong answer (tag present, content wrong)
           -0.1 -- malformed (no <answer> tag)
        """
        answer = _extract_answer_segment(solution_str)
        if answer is None:
            return -0.1  # malformed: missing <answer> tag

        if self.fmt == "mcq":
            return self._score_mcq(answer, ground_truth)
        return self._score_oe(answer, ground_truth)

    def _score_mcq(self, answer: str, ground_truth: str) -> float:
        """MCQ: extract first letter, compare case-insensitively. No alias or judge."""
        extracted = _extract_answer_letter(answer)
        return 1.0 if extracted == ground_truth.strip().upper()[:1] else 0.0

    def _score_oe(self, answer: str, ground_truth: str) -> float:
        """OE: exact match -> classifier/LLM-judge (if enabled)."""
        # Step 1: exact string match (case-insensitive, stripped)
        if answer.lower().strip() == ground_truth.lower().strip():
            return 1.0

        # Step 2: local verifier_3B classifier (preferred over vLLM judge)
        if self.enable_local_verifier and self.verifier_cfg is not None:
            return self._classifier_judge(answer, ground_truth)

        # Step 3: vLLM LLM-judge (fallback)
        if self.enable_llm_judge and self.vllm_cfg is not None:
            return self._llm_judge(answer, ground_truth)

        return 0.0

    def _classifier_judge(self, model_answer: str, ground_truth: str) -> float:
        """HTTP call to medical_o1_verifier_3B server (binary classifier)."""
        import requests

        url = f"http://{self.verifier_cfg.host}:{self.verifier_cfg.port}/score"
        payload = {"model_response": model_answer, "ground_truth": ground_truth}
        try:
            resp = requests.post(url, json=payload, timeout=120)
            return float(resp.json()["score"])
        except Exception as exc:
            LOG.warning(f"verifier_3B HTTP call failed: {exc}; defaulting to 0.0")
            return 0.0

    def _llm_judge(self, model_answer: str, ground_truth: str) -> float:
        """Synchronous HTTP call to running vLLM server for semantic equivalence check."""
        import requests  # stdlib-compatible; already in environment

        judge_prompt = (
            f"Is '{model_answer}' semantically equivalent to '{ground_truth}' "
            f"for a medical QA task? Answer only: yes or no."
        )
        url = f"http://{self.vllm_cfg.host}:{self.vllm_cfg.port}/v1/completions"
        payload = {
            "model": self.vllm_cfg.model,
            "prompt": judge_prompt,
            "max_tokens": 5,
            "temperature": 0,
        }
        try:
            resp = requests.post(url, json=payload, timeout=10)
            text = resp.json()["choices"][0]["text"].strip().lower()
            return 1.0 if text.startswith("yes") else 0.0
        except Exception as exc:
            LOG.warning(f"LLM-judge HTTP call failed: {exc}; defaulting to 0.0")
            return 0.0
