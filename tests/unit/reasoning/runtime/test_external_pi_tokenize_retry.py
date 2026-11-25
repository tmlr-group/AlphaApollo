"""Opt-in actual Node fetch tests against a local tokenizer; no model or Sim."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest


@pytest.mark.parametrize(
    "scenario",
    [
        "recover",
        "recover_compaction",
        "persistent",
        "cancel",
        "cancel_before",
        "deadline",
        "retry_after_seconds",
        "retry_after_date",
        "http400",
        "http401",
        "http500",
        "transient_502",
        "transient_reset",
        "transient_timeout",
        "cancel_inflight",
        "invalid_count",
        "exhausted",
    ],
)
def test_tokenizer_rate_limit_recovery_is_bounded_and_preserves_counting(tmp_path, scenario):
    cli = os.environ.get("ALPHAAPOLLO_TEST_PI_CLI")
    if not cli:
        pytest.skip("set ALPHAAPOLLO_TEST_PI_CLI; uses only a local fake tokenizer")
    node = shutil.which("node")
    assert node, "the real Pi test environment must provide its Node executable"
    extension = Path(__file__).resolve().parents[4] / (
        "alphaapollo/reasoning/agents/external/bridge/pi_extension.ts"
    )
    script = tmp_path / "tokenizer-fixture.mjs"
    script.write_text(r"""
import assert from "node:assert/strict";
import { createServer } from "node:http";
import { createRequire } from "node:module";
const require = createRequire(process.argv[2]);
const { createJiti } = require("jiti");
const { fitContext } = await createJiti(process.argv[2]).import(process.argv[3]);
const scenario = process.argv[4];
const attempts = [];
const controller = new AbortController();
let retryAt = 0;
const server = createServer(async (request, response) => {
  let text = "";
  for await (const chunk of request) text += chunk;
  assert.equal(request.url, "/tokenize", "never retry or invoke chat generation");
  attempts.push({ time: Date.now(), body: JSON.parse(text) });
  let status = 200;
  if (scenario.startsWith("recover") && attempts.length <= 2) status = 429;
  if (["persistent", "cancel", "deadline"].includes(scenario)) status = 429;
  if (scenario.startsWith("http")) status = Number(scenario.slice(4));
  if (scenario === "transient_502" && attempts.length === 1) status = 502;
  if (["transient_timeout", "cancel_inflight"].includes(scenario) && attempts.length === 1) {
    // Hold the first count past the per-attempt timeout (or past the caller's cancel).
    if (scenario === "cancel_inflight") {
      setTimeout(() => controller.abort(new Error("fixture cancellation")), 25);
    }
    await new Promise(resolve => setTimeout(resolve, 1000));
    if (response.destroyed) return;
  }
  if (scenario === "transient_reset" && attempts.length === 1) {
    request.socket.destroy();
    return;
  }
  if (scenario.startsWith("retry_after") && attempts.length === 1) {
    status = 429;
    if (scenario.endsWith("seconds")) {
      retryAt = Date.now() + 1000;
      response.setHeader("Retry-After", "1");
    } else {
      const date = new Date(Date.now() + 2000).toUTCString();
      retryAt = Date.parse(date);
      response.setHeader("Retry-After", date);
    }
  }
  if (scenario === "deadline") response.setHeader("Retry-After", "3600");
  response.writeHead(status, { "Content-Type": "application/json" });
  response.end(JSON.stringify(status === 200 ? {
    count: scenario === "invalid_count" ? 0 : scenario === "exhausted" ? 262149 : 123,
    max_model_len: 262144,
  } : { error: "fixture-only rejection" }));
  if (scenario === "cancel") {
    setTimeout(() => controller.abort(new Error("fixture cancellation")), 25);
  }
});
await new Promise(resolve => server.listen(0, "127.0.0.1", resolve));
const baseUrl = `http://127.0.0.1:${server.address().port}/v1`;
const context = {
  model: { api: "openai-completions", contextWindow: 262144, baseUrl },
  modelRegistry: { getApiKeyAndHeaders: async () => ({
    ok: true, apiKey: "fixture-only-key", headers: {},
  }) },
};
const payload = { model: "fixture", messages: [
  { role: "user", content: "count this exact payload" },
  { role: "assistant", content: "observed", reasoning_content: "prior reasoning" },
], max_tokens: 7, reasoning_effort: "xhigh" };
const original = JSON.stringify(payload);
const kind = scenario === "recover_compaction" ? "compaction" : "generation";
if (scenario === "cancel_before") controller.abort(new Error("fixture cancellation"));
const started = performance.now();
let result, failure;
try {
  result = await fitContext(payload, context, 262144, kind, controller.signal,
    scenario === "deadline" ? 80 : scenario === "transient_timeout" ? 300 : 10000);
} catch (error) { failure = error; }
const elapsed = performance.now() - started;
server.closeAllConnections();
await new Promise(resolve => server.close(resolve));
assert.equal(JSON.stringify(payload), original, "the input payload is never rewritten in place");
for (const attempt of attempts) {
  assert.deepEqual(attempt.body, attempts[0].body, "every retry counts the identical payload");
  assert.equal(attempt.body.messages[1].reasoning, "prior reasoning");
  assert.equal(attempt.body.chat_template_kwargs.reasoning_effort, "xhigh");
}
if (["recover", "retry_after", "transient"].some(prefix => scenario.startsWith(prefix))) {
  assert.equal(failure, undefined);
  assert.equal(attempts.length, scenario.startsWith("recover") ? 3 : 2);
  assert.equal(result.payload.max_tokens, kind === "compaction" ? 7 : 262144 - 123);
  assert.equal(result.budget.prompt_tokens, 123);
  assert.equal(result.budget.kind, kind);
  assert.equal(result.budget.tokenize_attempts, attempts.length);
  assert.ok(result.budget.tokenize_retry_wait_ms > 0);
  if (retryAt) assert.ok(attempts[1].time >= retryAt, "respect both forms of Retry-After");
} else if (["persistent", "deadline", "http400", "http401", "http500", "invalid_count"]
    .includes(scenario)) {
  // Counting failed: the request goes on with a conservative estimate, marked as such.
  assert.equal(failure, undefined);
  assert.equal(result.budget.tokenize_fallback, true);
  assert.equal(result.budget.kind, kind);
  assert.ok(result.budget.prompt_tokens >= 1);
  assert.equal(result.payload.max_tokens, 262144 - result.budget.prompt_tokens);
  if (scenario === "persistent") {
    assert.equal(attempts.length, 4);
    assert.equal(result.budget.tokenize_failure, "HTTP 429");
    assert.ok(elapsed < 5000, "attempt bound is independent of the larger deadline");
  } else if (scenario === "deadline") {
    assert.equal(attempts.length, 1);
    assert.equal(result.budget.tokenize_failure, "deadline");
    assert.ok(elapsed < 1000, "Retry-After must not reset or exceed the original deadline");
  } else {
    assert.equal(attempts.length, 1, "other HTTP failures are not retried");
    assert.equal(result.budget.tokenize_failure,
      scenario === "invalid_count" ? "invalid count" : `HTTP ${scenario.slice(4)}`);
  }
} else {
  assert.ok(failure, "a cancel or an exhausted context still fails");
  if (scenario.startsWith("cancel")) {
    assert.equal(attempts.length, scenario === "cancel_before" ? 0 : 1);
    assert.match(failure.message, /fixture cancellation/);
    assert.ok(elapsed < 1000);
  } else {
    assert.equal(scenario, "exhausted");
    assert.equal(attempts.length, 1);
    // pi.py parses these counts into the auditable context-exhaustion record.
    assert.equal(failure.message, "prompt exhausts context_limit; history was not " +
      "truncated (prompt_tokens=262149, context_limit=262144)");
  }
}
console.log(JSON.stringify({ scenario, calls: attempts.length, elapsed_ms: Math.ceil(elapsed) }));
""")
    completed = subprocess.run(
        [node, str(script), str(Path(cli).resolve()), str(extension), scenario],
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert completed.returncode == 0, completed.stderr
    assert json.loads(completed.stdout)["scenario"] == scenario
    records = [
        json.loads(line.split(":", 1)[1])
        for line in completed.stderr.splitlines()
        if line.startswith("ALPHAAPOLLO_PI_TOKENIZE_RETRY:")
    ]
    assert all(
        set(record)
        == {
            "kind",
            "failure",
            "attempt",
            "max_attempts",
            "retry_planned",
            "wait_ms",
            "elapsed_ms",
        }
        for record in records
    )
    assert "fixture-only-key" not in completed.stderr
    assert "127.0.0.1" not in completed.stderr
    assert "count this exact payload" not in completed.stderr
    if scenario == "transient_502":
        assert [record["failure"] for record in records] == ["HTTP 502"]
    if scenario == "transient_timeout":
        assert [record["failure"] for record in records] == ["attempt timeout"]
    if scenario == "transient_reset":
        assert [record["failure"] for record in records] == ["connection error"]
    if scenario == "persistent":
        assert len(records) == 4 and records[-1]["retry_planned"] is False
