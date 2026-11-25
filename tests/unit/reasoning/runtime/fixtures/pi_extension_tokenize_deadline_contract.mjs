import assert from "node:assert/strict";
import {createServer} from "node:http";
import loadExtension, {fitContext} from "../../../../../alphaapollo/reasoning/agents/external/bridge/pi_extension.ts";

// Real HTTP counting exercises deadline/cancellation, without a model or GPU.
let retryAfterSeconds = null;
let countRequests = 0;
const server = createServer((request, response) => {
  countRequests += 1;
  request.resume();
  request.on("end", () => {
    if (retryAfterSeconds !== null) {
      response.writeHead(429, {
        "Content-Type": "application/json",
        "Retry-After": String(retryAfterSeconds),
      });
      response.end(JSON.stringify({error: "rate limited"}));
      return;
    }
    setTimeout(() => {
      if (!response.destroyed) {
        response.writeHead(200, {"Content-Type": "application/json"});
        response.end(JSON.stringify({count: 23, max_model_len: 262144}));
      }
    }, 70);
  });
});
await new Promise(resolve => server.listen(0, "127.0.0.1", resolve));
const context = {
  model: {api: "openai-completions", contextWindow: 262144,
    baseUrl: `http://127.0.0.1:${server.address().port}/v1`, id: "fixture"},
  modelRegistry: {async getApiKeyAndHeaders() {return {ok: true, apiKey: "local"};}},
  abort() {this.aborted = true;},
};
const payload = {model: "fixture", max_tokens: 20, messages: [{role: "user", content: "count me"}]};
const writes = [];
const originalWrite = process.stderr.write;
try {
  const ordinary = await fitContext(payload, context, 262144, "generation");
  assert.deepEqual(ordinary.budget,
    {context_limit: 262144, prompt_tokens: 23, max_tokens: 262121, kind: "generation"});
  const configured = await fitContext(payload, context, 262144, "compaction", undefined, 400);
  assert.equal(configured.payload.max_tokens, 20); // Preserve the native summary reserve.
  assert.equal(configured.budget.tokenize_timeout_ms, 400);
  assert.ok(Number.isSafeInteger(configured.budget.tokenize_elapsed_ms));
  assert.ok(configured.budget.tokenize_elapsed_ms >= 0);
  // Every attempt times out: the request goes on with an estimate, it does not fail.
  const late = await fitContext(payload, context, 262144, "generation", undefined, 5);
  assert.equal(late.budget.tokenize_fallback, true);
  assert.ok(["attempt timeout", "deadline"].includes(late.budget.tokenize_failure));
  assert.equal(late.payload.max_tokens, 262144 - late.budget.prompt_tokens);
  assert.ok(late.budget.prompt_tokens >= 23);
  // Retry-After past the counting deadline falls back immediately without sleeping or retrying.
  retryAfterSeconds = 3600;
  countRequests = 0;
  try {
    const startedRetry = performance.now();
    const retryPastDeadline = await fitContext(payload, context, 262144, "generation", undefined, 200);
    assert.ok(performance.now() - startedRetry < 150);
    assert.equal(countRequests, 1);
    assert.equal(retryPastDeadline.budget.tokenize_attempts, undefined);
    assert.equal(retryPastDeadline.budget.tokenize_fallback, true);
    assert.equal(retryPastDeadline.budget.tokenize_failure, "deadline");
  } finally {
    retryAfterSeconds = null;
  }
  const caller = new AbortController();
  caller.abort(new Error("outer session cancelled"));
  await assert.rejects(fitContext(payload, context, 262144, "generation", caller.signal, 1000),
    /outer session cancelled/);
  for (const bad of [0, -1, 1.5, NaN, Infinity, 2147483648, true]) {
    await assert.rejects(fitContext(payload, context, 262144, "generation", undefined, bad),
      /invalid tokenize_timeout_s/);
  }

  for (const key of ["ALPHAAPOLLO_MCP_SERVERS", "ALPHAAPOLLO_INITIAL_CONTENT_PATH",
    "ALPHAAPOLLO_PI_IMAGE_HISTORY_MESSAGES", "ALPHAAPOLLO_PI_SAMPLING", "ALPHAAPOLLO_PI_AUDIT_PATH"]) {
    delete process.env[key];
  }
  process.env.ALPHAAPOLLO_PI_CONTEXT_LIMIT = "262144";
  process.env.ALPHAAPOLLO_PI_TOKENIZE_TIMEOUT_MS = "400";
  const handlers = new Map();
  const pi = {on(name, fn) {handlers.set(name, fn);}, setActiveTools() {}};
  process.stderr.write = chunk => {writes.push(String(chunk)); return true;};
  await loadExtension(pi);
  const prepared = await handlers.get("before_provider_request")({payload}, context);
  assert.equal(prepared.max_tokens, 262121);
  const receipt = writes.find(line => line.startsWith("ALPHAAPOLLO_PI_CONTEXT_BUDGET:"));
  assert.equal(JSON.parse(receipt.split(":").slice(1).join(":")).tokenize_timeout_ms, 400);
  delete process.env.ALPHAAPOLLO_PI_CONTEXT_LIMIT;
  handlers.clear();
  await loadExtension(pi);
  assert.deepEqual(await handlers.get("input")({}, context), {action: "handled"});
  assert.equal(context.aborted, true);
  process.exitCode = 0;
} finally {
  process.stderr.write = originalWrite;
  delete process.env.ALPHAAPOLLO_PI_CONTEXT_LIMIT;
  delete process.env.ALPHAAPOLLO_PI_TOKENIZE_TIMEOUT_MS;
  server.closeAllConnections();
  await new Promise(resolve => server.close(resolve));
}
