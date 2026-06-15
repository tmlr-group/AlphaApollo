# Copyright 2026 TMLR Group
# Apache License 2.0
"""RLTFJudge: synchronous vLLM-backed judge that returns both a binary verdict
and a natural-language critique in a single call.

The critique is returned to the environment so the model can refine its
answer (stage-2 generation). The binary verdict is used as the RL reward.

Usage::
    judge = RLTFJudge(vllm_cfg, domain="math")
    verdict, critique = judge.judge(
        question="...", answer="...", ground_truth="..."
    )
    # verdict: True (correct) / False (incorrect)
    # critique: str explanation
"""
from __future__ import annotations

import logging
import re
from typing import Optional, Tuple, Any

LOG = logging.getLogger(__name__)

_FALLBACK_CRITIQUE_CORRECT = (
    "Your answer is correct. Well done — the reasoning and final result are sound."
)
_FALLBACK_CRITIQUE_INCORRECT = (
    "Your answer appears to be incorrect. Please re-read the problem carefully, "
    "reconsider your approach, and verify each step before giving a final answer."
)


def _parse_judge_response(text: str) -> Tuple[Optional[bool], str]:
    """Parse 'Verdict: CORRECT/INCORRECT\\nCritique: ...' from raw model output.

    Returns:
        (is_correct, critique_text)
        is_correct is None when the verdict line is missing/ambiguous.
    """
    verdict: Optional[bool] = None
    critique: str = ""

    verdict_match = re.search(r"Verdict:\s*(CORRECT|INCORRECT)", text, re.IGNORECASE)
    if verdict_match:
        verdict = verdict_match.group(1).upper() == "CORRECT"

    critique_match = re.search(r"Critique:\s*(.*)", text, re.DOTALL | re.IGNORECASE)
    if critique_match:
        critique = critique_match.group(1).strip()

    return verdict, critique


class RLTFJudge:
    """Call a vLLM server to obtain a binary verdict AND a text critique.

    Args:
        vllm_cfg: OmegaConf DictConfig (or any object) with attributes:
                  .host, .port, .model
                  Optionally .max_tokens (default 512), .temperature (default 0)
        domain:   "math" or "medical"
        fmt:      for medical domain — "mcq" or "open_ended" (default "open_ended")
    """

    def __init__(self, vllm_cfg: Any, domain: str = "math", fmt: str = "open_ended") -> None:
        self.vllm_cfg = vllm_cfg
        self.domain = domain
        self.fmt = fmt

        from alphaapollo.core.environments.prompts.rltf import get_rltf_judge_prompt
        self._prompt_template = get_rltf_judge_prompt(domain=domain, fmt=fmt)

    def judge(
        self,
        question: str,
        answer: str,
        ground_truth: str,
    ) -> Tuple[bool, str]:
        """Return (is_correct, critique_text).

        Falls back gracefully on HTTP errors: verdict defaults to False,
        critique to a generic error message.
        """
        prompt = self._prompt_template.format(
            question=question,
            ground_truth=ground_truth,
            answer=answer,
        )

        url = f"http://{self.vllm_cfg.host}:{self.vllm_cfg.port}/v1/completions"
        max_tokens = getattr(self.vllm_cfg, "critique_max_tokens", 512)
        temperature = getattr(self.vllm_cfg, "critique_temperature", 0.0)

        payload = {
            "model": self.vllm_cfg.model,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }

        try:
            import requests
            resp = requests.post(url, json=payload, timeout=30)
            raw_text = resp.json()["choices"][0]["text"].strip()
        except Exception as exc:
            LOG.warning(f"RLTFJudge HTTP call failed: {exc}; defaulting to incorrect")
            return False, _FALLBACK_CRITIQUE_INCORRECT

        is_correct, critique = _parse_judge_response(raw_text)

        if is_correct is None:
            # Verdict line missing — fall back to simple "yes/no" heuristic
            lower = raw_text.lower()
            if lower.startswith("correct") or "verdict: correct" in lower:
                is_correct = True
            else:
                is_correct = False
            LOG.warning(f"RLTFJudge: could not parse verdict, inferred {is_correct!r}")

        if not critique:
            critique = _FALLBACK_CRITIQUE_CORRECT if is_correct else _FALLBACK_CRITIQUE_INCORRECT

        return is_correct, critique

    def score_only(self, question: str, answer: str, ground_truth: str) -> float:
        """Convenience wrapper — returns 1.0/0.0 scalar (for compatibility)."""
        is_correct, _ = self.judge(question=question, answer=answer, ground_truth=ground_truth)
        return 1.0 if is_correct else 0.0
