import assert from "node:assert/strict";
import {estimatePromptTokens, fitContext, resetTokenizeCalibration} from "../../../../../alphaapollo/reasoning/agents/external/bridge/pi_extension.ts";

// /tokenize under a loaded gateway: 502s, then success; or 502s that never end.
const originalFetch = globalThis.fetch;
let failures = 0;
let calls = 0;
// What a server would count: about 4 bytes of text per token, 300 tokens per camera image.
const realCount = (body) => {
  let images = 0;
  const text = JSON.stringify(body.messages, (_key, value) =>
    typeof value === "string" && value.startsWith("data:") ? (images += 1, "") : value);
  return Math.ceil(Buffer.byteLength(text) / 4) + 300 * images;
};
globalThis.fetch = async (url, options) => {
  calls += 1;
  if (failures > 0) {
    failures -= 1;
    return new Response("bad gateway", {status: 502});
  }
  const body = JSON.parse(options.body);
  return new Response(JSON.stringify({count: realCount(body), max_model_len: 131072}), {status: 200});
};
const context = {
  model: {api: "openai-completions", contextWindow: 131072, baseUrl: "http://gateway:19400/v1", id: "fixture"},
  modelRegistry: {async getApiKeyAndHeaders() {return {ok: true, apiKey: "local"};}},
};
const image = {type: "image_url", image_url: {url: "data:image/png;base64," + "A".repeat(400000)}};
const turn = (index) => [
  {role: "user", content: [{type: "text", text: `observation ${index} `.repeat(200)}, image]},
  {role: "assistant", content: `I will move the left arm, step ${index}. `.repeat(20)},
];
const payloadAt = (turns) => ({model: "fixture", max_tokens: 1000,
  messages: [{role: "system", content: "You control a robot."}, ...Array.from({length: turns}, (_, i) => turn(i)).flat()]});
try {
  resetTokenizeCalibration();
  // Two 502s, then a count: the real count is used, the retries are recorded.
  failures = 2;
  const first = await fitContext(payloadAt(2), context, 131072, "generation");
  assert.equal(calls, 3);
  assert.equal(first.budget.tokenize_attempts, 3);
  assert.equal(first.budget.tokenize_fallback, undefined);
  const measured = first.budget.prompt_tokens;
  assert.equal(measured, realCount(payloadAt(2)));

  // The gateway keeps failing: no error, an estimate marked as such, within the window.
  failures = 1000;
  const started = performance.now();
  const later = payloadAt(8);
  const estimated = await fitContext(later, context, 131072, "generation");
  assert.ok(performance.now() - started < 25000);
  assert.equal(estimated.budget.tokenize_fallback, true);
  assert.equal(estimated.budget.tokenize_failure, "HTTP 502");
  // It errs high: more prompt tokens than the gateway would have counted (images
  // included), so less is left for the completion and compaction comes earlier.
  const truth = realCount(later);
  assert.ok(estimated.budget.prompt_tokens > truth, `${estimated.budget.prompt_tokens} <= ${truth}`);
  assert.ok(estimated.budget.prompt_tokens > measured);
  assert.equal(estimated.payload.max_tokens, 131072 - estimated.budget.prompt_tokens);
  // Image data is not counted as text: the estimate stays far below the byte count.
  assert.ok(estimatePromptTokens(later) < Buffer.byteLength(JSON.stringify(later)) / 10);

  // An estimate close to the limit still leaves a minimum completion budget.
  const extra = 2 * (131072 - 2000 - estimatePromptTokens(later));
  const near = {...later, messages: [...later.messages, {role: "user", content: "x".repeat(extra)}]};
  const nearEstimate = estimatePromptTokens(near);
  assert.ok(nearEstimate > 131072 - 4096 && nearEstimate < 131072, `${nearEstimate}`);
  const clamped = await fitContext(near, context, 131072, "generation");
  assert.equal(clamped.budget.tokenize_fallback, true);
  assert.equal(clamped.payload.max_tokens, 4096);
  assert.equal(clamped.budget.prompt_tokens, 131072 - 4096);

  // An estimate that fills the whole context fails locally with the clear error,
  // as a counted prompt that long does; nothing is sent with a clamped budget.
  const huge = {...later, messages: [...later.messages, {role: "user", content: "x".repeat(400000)}]};
  assert.ok(estimatePromptTokens(huge) >= 131072);
  await assert.rejects(fitContext(huge, context, 131072, "generation"),
    /prompt exhausts context_limit; history was not truncated \(estimated prompt_tokens=\d+, context_limit=131072, tokenize failed: HTTP 502\)/);

  // A caller cancel is never turned into an estimate.
  const caller = new AbortController();
  caller.abort(new Error("outer session cancelled"));
  await assert.rejects(fitContext(later, context, 131072, "generation", caller.signal), /outer session cancelled/);
  process.exitCode = 0;
} finally {
  globalThis.fetch = originalFetch;
}
