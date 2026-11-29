import assert from "node:assert/strict";
import loadExtension from "../../../../../alphaapollo/reasoning/agents/external/bridge/pi_extension.ts";

delete process.env.ALPHAAPOLLO_INITIAL_CONTENT_PATH;
delete process.env.ALPHAAPOLLO_PI_IMAGE_HISTORY_MESSAGES;
process.env.ALPHAAPOLLO_MCP_SERVERS = "{}";
const writes = [];
const originalWrite = process.stderr.write.bind(process.stderr);
process.stderr.write = (chunk) => { writes.push(String(chunk)); return true; };
const load = async (sampling) => {
  process.env.ALPHAAPOLLO_PI_SAMPLING = JSON.stringify(sampling);
  const handlers = new Map();
  await loadExtension({ on(name, handler) { handlers.set(name, handler); }, setActiveTools() {} });
  return handlers.get("before_provider_request");
};
const payload = { model: "qwen", messages: [{ role: "user", content: "hi" }], max_tokens: 20 };
const context = (baseUrl) => {
  const state = { aborted: false };
  return { state, model: { api: "openai-completions", baseUrl }, abort() { state.aborted = true; } };
};

try {
  // Configured: every request to an OpenAI-compatible server carries the budget.
  const withBudget = { temperature: 1, thinking_token_budget: 1536 };
  const apply = await load(withBudget);
  for (const baseUrl of ["http://127.0.0.1:19400/v1", "http://127.0.0.1:14080/v1"]) {
    const local = context(baseUrl);
    assert.deepEqual(apply({ payload }, local), { ...payload, ...withBudget });
    assert.equal(local.state.aborted, false);
  }
  // OpenAI's own API never receives it: the request is refused, nothing is sent.
  for (const baseUrl of ["https://api.openai.com/v1", "https://eu.api.openai.com/v1"]) {
    const official = context(baseUrl);
    assert.equal(apply({ payload }, official), null);
    assert.equal(official.state.aborted, true);
    assert.equal(process.exitCode, 1);
    process.exitCode = 0;
  }
  assert.ok(writes.some((line) => line.includes("thinking_token_budget is for OpenAI-compatible servers")));

  // Not configured: the field is absent, whatever the endpoint.
  const plain = { temperature: 1 };
  const without = await load(plain);
  for (const baseUrl of ["http://127.0.0.1:19400/v1", "https://api.openai.com/v1"]) {
    const result = without({ payload }, context(baseUrl));
    assert.deepEqual(result, { ...payload, ...plain });
    assert.equal("thinking_token_budget" in result, false);
  }
  assert.equal(process.exitCode ?? 0, 0);
} finally {
  process.stderr.write = originalWrite;
}
