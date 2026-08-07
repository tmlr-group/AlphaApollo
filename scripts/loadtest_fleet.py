#!/usr/bin/env python3
"""Compare L2-only routing against in-process replica balancing (D5).

    python scripts/loadtest_fleet.py --fleet config/examples/generation_fleet_a100_2.json

Runs the same request mix twice against a live fleet -- once with
``balance_replicas=False`` (every call goes to the model's L2 router) and once
with it on (the backend picks a raw replica from live in-flight/EWMA signals) --
and prints per-endpoint counters for both.

The comparison is only meaningful on identical hardware in the same session:
the two arms differ solely in routing policy. Exit code is non-zero if any call
failed in either arm.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from alphaapollo.common.generation import (  # noqa: E402
    FleetBackend,
    GenerationRequest,
    RequestContext,
    SamplingOptions,
    load_registry,
)

_PROMPT = "Reply briefly and end with ANSWER: ok"


def _request(index: int, *, model: str, concurrency: int, max_tokens: int) -> GenerationRequest:
    """Build one call, alternating capability so both models see traffic."""
    capability = "reasoning" if index % 2 else "code"
    return GenerationRequest(
        model=model,
        messages=[{"role": "user", "content": _PROMPT}],
        sampling=SamplingOptions(temperature=0.0, max_tokens=max_tokens),
        context=RequestContext(
            capabilities=[capability],
            priority=1 if index % 10 == 0 else 0,
            routing_key=f"load-worker-{index % concurrency}",
            task_id=f"load-{index}",
        ),
    )


async def _run_calls(
    backend: FleetBackend,
    *,
    model: str,
    count: int,
    concurrency: int,
    max_tokens: int,
) -> list[Exception]:
    semaphore = asyncio.Semaphore(concurrency)

    async def one(index: int) -> Exception | None:
        request = _request(index, model=model, concurrency=concurrency, max_tokens=max_tokens)
        async with semaphore:
            try:
                # generate() is blocking; keep the event loop free.
                await asyncio.to_thread(backend.generate, request)
            except Exception as exc:  # noqa: BLE001 - a load test reports, never aborts
                return exc
        return None

    outcomes = await asyncio.gather(*(one(index) for index in range(count)))
    return [outcome for outcome in outcomes if isinstance(outcome, Exception)]


def _print_stats(label: str, stats: dict) -> None:
    print(f"\n=== {label} ===")
    print(
        f"{'endpoint':<34} {'requests':>8} {'inflight':>8} "
        f"{'errors':>7} {'failover':>8} {'p50 ms':>9} {'p95 ms':>9}"
    )
    for url, row in stats.items():
        print(
            f"{url:<34} {row['requests']:>8} {row['in_flight']:>8} "
            f"{row['errors']:>7} {row['failovers']:>8} "
            f"{row['p50_ms']:>9.1f} {row['p95_ms']:>9.1f}"
        )


async def _run_mode(args, *, balance: bool) -> int:
    registry = load_registry(args.fleet)
    backend = FleetBackend(
        registry,
        api_key=args.api_key,
        balance_replicas=balance,
    )
    errors = await _run_calls(
        backend,
        model=registry.default_model,
        count=args.n,
        concurrency=args.concurrency,
        max_tokens=args.max_tokens,
    )
    _print_stats("balance on" if balance else "balance off", backend.stats())
    if errors:
        print(f"failed calls: {len(errors)}; first error: {errors[0]}")
    return len(errors)


async def _main(args) -> int:
    failures = 0
    failures += await _run_mode(args, balance=False)
    failures += await _run_mode(args, balance=True)
    return 1 if failures else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fleet", default="config/examples/generation_fleet.json")
    parser.add_argument("--n", type=int, default=200)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--max-tokens", type=int, default=16)
    parser.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", "EMPTY"))
    args = parser.parse_args()
    if args.n < 1 or args.concurrency < 1 or args.max_tokens < 1:
        parser.error("--n, --concurrency, and --max-tokens must be positive")
    return asyncio.run(_main(args))


if __name__ == "__main__":
    raise SystemExit(main())
