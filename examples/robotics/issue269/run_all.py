"""Run the predeclared Issue 269 cases in order for one matched condition."""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Sequence
from typing import Any

from .run_agent_case import run_case as run_codex_case
from .run_direct import run_case as run_direct_case
from .spec import CASE_ORDER

_RUNNERS: dict[str, Callable[..., dict[str, Any]]] = {
    "direct": run_direct_case,
    "codex_pi05_only": run_codex_case,
}


def run_cases(
    condition: str,
    *,
    case_ids: Sequence[str] = CASE_ORDER,
) -> tuple[list[dict[str, Any]], bool]:
    """Run every requested case, retaining failures and preserving declared order."""

    if condition not in _RUNNERS:
        raise ValueError(f"condition must be one of {sorted(_RUNNERS)}")
    requested = tuple(case_ids)
    unknown = sorted(set(requested) - set(CASE_ORDER))
    if unknown:
        raise ValueError(f"unknown Issue 269 cases: {unknown}")
    ordered = tuple(case_id for case_id in CASE_ORDER if case_id in requested)
    if ordered != requested:
        raise ValueError(f"cases must follow declared order {list(CASE_ORDER)}")

    runner = _RUNNERS[condition]
    results: list[dict[str, Any]] = []
    failed = False
    for case_id in ordered:
        print(f"[issue269] starting {condition} {case_id}", flush=True)
        try:
            result = runner(case_id=case_id)
        except Exception as exc:  # one failed case must not erase the remaining attempts
            failed = True
            result = {
                "case_id": case_id,
                "condition": condition,
                "status": "runtime_failure",
                "error_type": type(exc).__name__,
                "error": str(exc),
            }
            print(f"[issue269] failed {condition} {case_id}: {type(exc).__name__}: {exc}")
        else:
            result = {"condition": condition, "status": "completed", **result}
            print(f"[issue269] completed {condition} {case_id}", flush=True)
        results.append(result)
    return results, failed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--condition", required=True, choices=tuple(_RUNNERS))
    parser.add_argument(
        "--case",
        dest="cases",
        action="append",
        choices=CASE_ORDER,
        help="run one case; repeat in C1-C4 order (default: all four)",
    )
    args = parser.parse_args()
    results, failed = run_cases(args.condition, case_ids=tuple(args.cases or CASE_ORDER))
    print(json.dumps(results, indent=2, sort_keys=True))
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
