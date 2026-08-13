"""Phase-0 live validation against the real vLLM API (run on A100-1).

Proves the telemetry seam works with REAL provider usage, not a fixture: make a real
Qwen3.5-27B call through OpenAICompatibleBackend, take the usage dict the backend
returns, run it through GenerationTelemetry.from_usage -> sink.emit -> sink.drain ->
to_cost_delta, and check the resulting CostProgressRecord carries real non-zero tokens.

This is the one thing a fixture cannot prove: that `from_usage` parses the shape vLLM
actually returns. Also exercises the run_dir layout so the generation subtree lands
where the contract says.

Usage (on A100-1, API bound to 127.0.0.1):
    /data/jinbo/envs/apollo-vllm/bin/python scripts/validate_telemetry_live.py
"""

from __future__ import annotations

import sys
from pathlib import Path

from alphaapollo.common.generation import OpenAICompatibleBackend
from alphaapollo.common.generation.types import GenerationRequest, SamplingOptions
from alphaapollo.reasoning.eval.run_dir import RunDirLayout
from alphaapollo.reasoning.eval.telemetry import (
    GenerationTelemetry,
    InMemoryTelemetrySink,
    to_cost_delta,
)

BASE_URL = "http://127.0.0.1:18901/v1"
MODEL = "Qwen/Qwen3.5-27B"


def main() -> int:
    run = RunDirLayout(
        Path(sys.argv[1]) if len(sys.argv) > 1 else Path("runs/telemetry-live")
    ).ensure()
    gen_dir = run.ensure_generation()

    backend = OpenAICompatibleBackend(base_url=BASE_URL)
    request = GenerationRequest(
        model=MODEL,
        messages=[{"role": "user", "content": "Reply with just the number 7."}],
        sampling=SamplingOptions(temperature=0.6, max_tokens=512, n=1),
    )
    response = backend.generate(request)

    # The seam: solver would emit this; the loop would drain and fold it into cost_delta.
    sink = InMemoryTelemetrySink()
    sink.emit(GenerationTelemetry.from_usage(response.usage))
    cost = to_cost_delta(sink.drain())

    (gen_dir / "usage.txt").write_text(str(dict(response.usage)))

    print("=== Phase 0 telemetry — live vLLM validation ===")
    print("raw usage      :", dict(response.usage))
    print("answer         :", repr(response.first.content[:80]))
    print(f"cost_delta     : tokens={cost.tokens} reasoning_tokens={cost.reasoning_tokens}")
    print("run_dir        :", run.root)
    print("generation dir :", gen_dir, "(exists:", gen_dir.is_dir(), ")")

    provider_total = response.usage.get("total_tokens")
    # The seam must reproduce the provider's own total, not just "something > 0".
    ok = cost.tokens > 0 and (provider_total is None or cost.tokens == int(provider_total))
    print(
        "check          : cost.tokens == provider total_tokens ->",
        cost.tokens,
        "==",
        provider_total,
        "?",
        ok,
    )
    print("OVERALL:", "PASS" if ok else "FAIL", "(real token usage parsed into cost_delta)")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
