#!/usr/bin/env python3
"""Soak a real fleet with layered waves of concurrent calls from many agents.

    python scripts/stress_generation_fleet.py \
        --fleet config/examples/generation_fleet_a100_2.json --tasks 512 --layers 4

A smooth request stream is the easy case for a router. This harness generates
the hard one: ``--layers`` barriers, each releasing a burst of concurrent calls
from ``--agents`` distinct routing keys with a mixed capability profile. Between
waves the fleet drains, so in-flight accounting, EWMA decay, and circuit state
are all exercised repeatedly rather than reaching a steady state once.

The run fails (non-zero exit) if any call errored or if any endpoint is left
with residual in-flight counters -- a leak there means the backend lost track of
a request, which would silently corrupt every later balancing decision.

Provenance: this replaces ``scripts/stress_multi_agent_fleet.py`` from #135,
which drove the same fleet through the ``multi_agent`` AgentPool/task-graph
engine. That engine is superseded (see #160), so the DAG layer is gone; what is
preserved is the property the evidence was about -- the *router* under bursty
concurrent load from many distinct sessions.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from collections import Counter
from dataclasses import dataclass
from math import ceil
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from alphaapollo.common.generation import (  # noqa: E402
    FleetBackend,
    GenerationRequest,
    RequestContext,
    SamplingOptions,
    load_registry,
)

_CODE_CAPABILITIES = ("code", "fast", "draft")
_REASONING_CAPABILITIES = ("reasoning", "verify", "hard")
_PROMPT_SUFFIX = "Return one short result and end with ANSWER: ok"


@dataclass(frozen=True)
class TaskSpec:
    """One unit of load: which wave it belongs to and how it should route."""

    task_id: str
    layer: int
    capability: str
    routing_key: str
    priority: int


def agent_ids(count: int, *, reasoning_ratio: float = 0.5) -> list[str]:
    """Name the logical agents, split across the two specialist families.

    These become ``RequestContext.routing_key`` values, so the count controls
    how many distinct affinity sessions the fleet sees -- one agent is one
    sticky session, not one process.
    """
    reasoning_count = min(count - 1, max(1, round(count * reasoning_ratio)))
    code_count = count - reasoning_count
    return [f"code-agent-{index:03d}" for index in range(code_count)] + [
        f"reasoning-agent-{index:03d}" for index in range(reasoning_count)
    ]


def build_task_specs(
    *,
    count: int,
    layers: int,
    agents: int,
    reasoning_ratio: float = 0.5,
) -> list[TaskSpec]:
    """Lay out ``count`` tasks over ``layers`` barriers, deterministically.

    The capability mix is a fixed function of the task index rather than a
    sample, so two runs of the same shape put the same load on the same models
    -- otherwise an l2-vs-inprocess comparison would be measuring the dice.
    """
    names = agent_ids(agents, reasoning_ratio=reasoning_ratio)
    code_agents = [name for name in names if name.startswith("code-")]
    reasoning_agents = [name for name in names if name.startswith("reasoning-")]
    width = ceil(count / layers)

    specs: list[TaskSpec] = []
    for index in range(count):
        # width = ceil(count / layers) bounds this at layers - 1 for every
        # (count, layers) pair, including ragged ones -- no clamp needed.
        layer = index // width
        sample = ((index * 37) % 100) / 100.0
        if sample < reasoning_ratio:
            capability = _REASONING_CAPABILITIES[index % len(_REASONING_CAPABILITIES)]
            pool = reasoning_agents or code_agents
        else:
            capability = _CODE_CAPABILITIES[index % len(_CODE_CAPABILITIES)]
            pool = code_agents or reasoning_agents
        specs.append(
            TaskSpec(
                task_id=f"layer-{layer:02d}-task-{index:05d}",
                layer=layer,
                capability=capability,
                routing_key=pool[index % len(pool)],
                priority=1 if index % 10 == 0 else 0,
            )
        )
    return specs


def _request(spec: TaskSpec, *, model: str, max_tokens: int) -> GenerationRequest:
    return GenerationRequest(
        model=model,
        messages=[
            {
                "role": "user",
                "content": (
                    f"Simulated fine-grained {spec.capability} sub-task "
                    f"{spec.task_id}. {_PROMPT_SUFFIX}"
                ),
            }
        ],
        sampling=SamplingOptions(temperature=0.0, max_tokens=max_tokens),
        context=RequestContext(
            capabilities=[spec.capability],
            priority=spec.priority,
            routing_key=spec.routing_key,
            task_id=spec.task_id,
        ),
    )


async def run_waves(
    backend: FleetBackend,
    specs: list[TaskSpec],
    *,
    model: str,
    concurrency: int,
    max_tokens: int,
) -> dict:
    """Run each layer to completion before releasing the next one."""
    semaphore = asyncio.Semaphore(concurrency)
    failures: dict[str, str] = {}
    assignments: Counter[str] = Counter()

    async def one(spec: TaskSpec) -> None:
        async with semaphore:
            try:
                await asyncio.to_thread(
                    backend.generate, _request(spec, model=model, max_tokens=max_tokens)
                )
            except Exception as exc:  # noqa: BLE001 - a soak test reports, never aborts
                failures[spec.task_id] = f"{type(exc).__name__}: {exc}"
                return
        assignments[spec.routing_key] += 1

    by_layer: dict[int, list[TaskSpec]] = {}
    for spec in specs:
        by_layer.setdefault(spec.layer, []).append(spec)

    started = time.perf_counter()
    for layer in sorted(by_layer):
        # The barrier is the point: bursts, not a steady stream.
        await asyncio.gather(*(one(spec) for spec in by_layer[layer]))
    wall_s = time.perf_counter() - started

    return {
        "tasks": len(specs),
        "layers": len(by_layer),
        "concurrency": concurrency,
        "wall_s": round(wall_s, 3),
        "tasks_per_s": round(len(specs) / wall_s, 3) if wall_s else 0.0,
        "succeeded": len(specs) - len(failures),
        "failures": failures,
        "agent_assignments": dict(sorted(assignments.items())),
    }


def _print_endpoint_stats(stats: dict) -> None:
    print(
        f"{'endpoint':<34} {'requests':>8} {'inflight':>8} {'errors':>7} "
        f"{'failover':>8} {'p50':>8} {'p95':>8} {'p99':>8}"
    )
    for url, row in stats.items():
        print(
            f"{url:<34} {row['requests']:>8} {row['in_flight']:>8} "
            f"{row['errors']:>7} {row['failovers']:>8} "
            f"{row['p50_ms']:>8.1f} {row['p95_ms']:>8.1f} {row['p99_ms']:>8.1f}"
        )


async def run_mode(args, *, balance: bool) -> dict:
    registry = load_registry(args.fleet)
    backend = FleetBackend(registry, api_key=args.api_key, balance_replicas=balance)
    specs = build_task_specs(
        count=args.tasks,
        layers=args.layers,
        agents=args.agents,
        reasoning_ratio=args.reasoning_ratio,
    )
    if args.warmup:
        warmup_specs = build_task_specs(
            count=args.warmup,
            layers=1,
            agents=args.agents,
            reasoning_ratio=args.reasoning_ratio,
        )
        await run_waves(
            backend,
            warmup_specs,
            model=registry.default_model,
            concurrency=min(args.concurrency, args.warmup),
            max_tokens=args.max_tokens,
        )
        # Warm-up traffic exists to fill caches, not to be measured.
        backend.reset_stats()

    result = await run_waves(
        backend,
        specs,
        model=registry.default_model,
        concurrency=args.concurrency,
        max_tokens=args.max_tokens,
    )
    result["mode"] = "inprocess" if balance else "l2"
    result["agents"] = args.agents
    result["reasoning_ratio"] = args.reasoning_ratio
    result["endpoint_stats"] = backend.stats()

    print(f"\n=== {result['mode']} ===")
    print(
        f"agents={args.agents} tasks={args.tasks} layers={args.layers} "
        f"concurrency={args.concurrency} wall={result['wall_s']:.3f}s "
        f"throughput={result['tasks_per_s']:.3f} tasks/s "
        f"failures={len(result['failures'])}"
    )
    _print_endpoint_stats(result["endpoint_stats"])
    return result


async def _main(args) -> int:
    balances = {"l2": [False], "inprocess": [True], "both": [False, True]}[args.mode]
    results = [await run_mode(args, balance=balance) for balance in balances]
    if args.json_out:
        output = Path(args.json_out)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(results, indent=2), encoding="utf-8")
    failed = any(
        result["failures"]
        or result["succeeded"] != args.tasks
        or any(row["in_flight"] for row in result["endpoint_stats"].values())
        for result in results
    )
    return 1 if failed else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fleet", required=True)
    parser.add_argument("--mode", choices=("l2", "inprocess", "both"), default="both")
    parser.add_argument("--agents", type=int, default=32)
    parser.add_argument("--tasks", type=int, default=512)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--concurrency", type=int, default=32)
    parser.add_argument("--reasoning-ratio", type=float, default=0.5)
    parser.add_argument("--warmup", type=int, default=32)
    parser.add_argument("--max-tokens", type=int, default=16)
    parser.add_argument("--json-out")
    parser.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", "EMPTY"))
    args = parser.parse_args()
    if args.agents < 2 or args.tasks < 1 or args.layers < 1:
        parser.error("--agents must be >=2; --tasks and --layers must be positive")
    if args.layers > args.tasks:
        parser.error("--layers cannot exceed --tasks")
    if args.concurrency < 1:
        parser.error("--concurrency must be positive")
    if not 0.0 < args.reasoning_ratio < 1.0:
        parser.error("--reasoning-ratio must be between 0 and 1")
    if args.warmup < 0 or args.max_tokens < 1:
        parser.error("warmup must be non-negative; --max-tokens must be positive")
    return asyncio.run(_main(args))


if __name__ == "__main__":
    raise SystemExit(main())
