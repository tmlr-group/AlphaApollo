# Copyright 2026 TMLR Group
# Apache License 2.0
"""SearchR1AnswerVerifier: standalone answer scoring for the search_r1 environment.

Thin wrapper around ``compute_score`` / ``compute_score_subem`` from
``alphaapollo.core.generation.verl.utils.reward_score.search_r1_like_qa_em``.
Exposes a familiar ``score(solution_str, ground_truth) -> float`` interface so
the environment's ``_get_reward`` path mirrors the medical training verifier.

Ground-truth format:
    ``ground_truth`` is a dict with a ``"target"`` key holding a list of
    acceptable answer strings:

        {"target": ["hamlet", "The Tragedy of Hamlet"]}

    A plain string is also accepted and wrapped on the caller's behalf. This
    matches the format produced by the Search-R1 open-source preprocess
    pipeline (PeterJinGo/nq_hotpotqa_train).
"""
from __future__ import annotations

import logging
from typing import Any, Dict, Union

LOG = logging.getLogger(__name__)

GroundTruth = Union[str, Dict[str, Any]]


class SearchR1AnswerVerifier:
    """Score a model response against Search-R1 style ground truth.

    Args:
        method: ``"em"`` for exact match (Search-R1 default), ``"subem"`` for
            substring match (useful for HotpotQA free-form answers).
        format_score: Reward for a well-formed but incorrect answer.
        score:        Reward for a correct answer.
    """

    def __init__(
        self,
        method: str = "em",
        format_score: float = 0.0,
        correct_score: float = 1.0,
    ) -> None:
        if method not in ("em", "subem"):
            raise ValueError(f"method must be 'em' or 'subem', got {method!r}")
        self.method = method
        self.format_score = format_score
        self.correct_score = correct_score

    @staticmethod
    def _normalise_ground_truth(ground_truth: GroundTruth) -> Dict[str, Any]:
        """Accept either a bare string or a pre-built ``{"target": [...]}``
        dict and always return a dict in the shape ``compute_score`` expects."""
        if isinstance(ground_truth, dict):
            if "target" not in ground_truth:
                raise KeyError(
                    "ground_truth dict is missing the required 'target' key; "
                    f"got keys={list(ground_truth.keys())}"
                )
            target = ground_truth["target"]
            if isinstance(target, str):
                target = [target]
            return {"target": list(target)}
        if isinstance(ground_truth, (list, tuple)):
            return {"target": [str(x) for x in ground_truth]}
        if isinstance(ground_truth, str):
            return {"target": [ground_truth]}
        raise TypeError(
            f"Unsupported ground_truth type: {type(ground_truth)!r}; expected "
            "str, list, tuple, or dict with a 'target' key."
        )

    def score_response(self, solution_str: str, ground_truth: GroundTruth) -> float:
        gt = self._normalise_ground_truth(ground_truth)
        # Lazy import so the module can be unit-tested without the full verl env
        from alphaapollo.core.generation.verl.utils.reward_score.search_r1_like_qa_em import (
            compute_score,
            compute_score_subem,
        )
        fn = compute_score if self.method == "em" else compute_score_subem
        try:
            return float(
                fn(
                    solution_str=solution_str,
                    ground_truth=gt,
                    format_score=self.format_score,
                    score=self.correct_score,
                )
            )
        except Exception as exc:  # defensive: scoring failures should not kill training
            LOG.warning(f"SearchR1 scoring failed: {exc}; defaulting to 0.0")
            return 0.0

    # Alias used by the environment's _get_reward path (mirrors medical verifier API).
    def score(self, solution_str: str, ground_truth: GroundTruth) -> float:  # type: ignore[override]
        return self.score_response(solution_str, ground_truth)
