"""Bounded textual assertions over exact artifact bytes, never general certification."""

from __future__ import annotations

import json
import time

from .base import VerificationRequest
from .witness import RecomputeResult

CHECKER_ID = "artifact-text-assertions"


def validate_plan(value):
    if not isinstance(value, dict) or set(value) != {"claims", "budget"}:
        raise ValueError("plan requires claims and budget")
    claims, budget = value["claims"], value["budget"]
    if not isinstance(budget, dict) or set(budget) != {"max_claims", "max_bytes", "max_seconds"}:
        raise ValueError("budget requires max_claims, max_bytes and max_seconds")
    for name, ceiling in (("max_claims", 32), ("max_bytes", 65536), ("max_seconds", 2)):
        if type(budget[name]) is not int or not 1 <= budget[name] <= ceiling:
            raise ValueError(f"{name} must be an integer from 1 to {ceiling}")
    if not isinstance(claims, list) or not 1 <= len(claims) <= 32:
        raise ValueError("declare 1–32 claims, including any outside the checking budget")
    ids = set()
    for claim in claims:
        if not isinstance(claim, dict) or set(claim) != {"id", "operator", "text"}:
            raise ValueError("each claim requires id, operator and text")
        if (
            not isinstance(claim["id"], str)
            or not 1 <= len(claim["id"]) <= 80
            or claim["id"] in ids
        ):
            raise ValueError("claim ids must be unique nonempty text up to 80 characters")
        ids.add(claim["id"])
        if claim["operator"] not in {"equals", "contains", "excludes"}:
            raise ValueError("supported assertions are equals, contains and excludes")
        if not isinstance(claim["text"], str) or not 1 <= len(claim["text"].encode()) <= 4096:
            raise ValueError("assertion text must contain 1–4096 UTF-8 bytes")
    return value


def recompute(request: VerificationRequest) -> RecomputeResult:
    plan = validate_plan(json.loads(request.problem))
    claims, budget = plan["claims"], plan["budget"]
    started = time.monotonic()
    size = len(request.candidate.encode())
    rows = []
    for index, claim in enumerate(claims):
        if (
            size > budget["max_bytes"]
            or index >= budget["max_claims"]
            or time.monotonic() - started >= budget["max_seconds"]
        ):
            rows.append({**claim, "state": "uncovered", "reason": "budget_exhausted"})
            continue
        offset = request.candidate.find(claim["text"])
        passed = {
            "equals": request.candidate == claim["text"],
            "contains": offset >= 0,
            "excludes": offset < 0,
        }[claim["operator"]]
        start = max(offset, 0)
        rows.append(
            {
                **claim,
                "state": "supported" if passed else "refuted",
                "evidence": {
                    "candidate_sha256": request.candidate_sha256,
                    "match_offset": offset if offset >= 0 else None,
                    "excerpt": request.candidate[start : start + 512],
                    "scope": "complete UTF-8 artifact; excerpt may be truncated",
                },
            }
        )
    counts = {
        state: sum(row["state"] == state for row in rows)
        for state in ("supported", "refuted", "uncovered")
    }
    return RecomputeResult(
        passed=counts["supported"] == len(rows),
        feedback="Text assertions only; no finding does not establish general correctness.",
        recompute_log=(
            f"Checked {len(rows) - counts['uncovered']} of {len(rows)} declared assertions "
            f"against SHA256 {request.candidate_sha256}",
        ),
        details={
            "schema": "apollo.artifact-claims.v1",
            "outcome": "incomplete"
            if counts["uncovered"]
            else "refuted"
            if counts["refuted"]
            else "supported",
            "claims": rows,
            "coverage": {
                "declared": len(rows),
                "checked": len(rows) - counts["uncovered"],
                **counts,
            },
            "budget": budget,
            "usage": {
                "model_calls": 0,
                "checked_bytes": size if size <= budget["max_bytes"] else 0,
                "elapsed_seconds": time.monotonic() - started,
            },
            "authority": "bounded_text_assertions",
            "general_correctness": "not_established",
        },
    )
