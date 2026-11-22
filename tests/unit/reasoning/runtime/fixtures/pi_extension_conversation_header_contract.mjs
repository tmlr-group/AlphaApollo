import assert from "node:assert/strict";
import loadExtension, { routeConversation } from "../../../../../alphaapollo/reasoning/agents/external/bridge/pi_extension.ts";

process.env.ALPHAAPOLLO_MCP_SERVERS = "{}";
const load = async () => {
  const registered = new Map();
  await loadExtension({ on(name, handler) { registered.set(name, handler); }, setActiveTools() {} });
  return registered;
};
const gateway = { api: "openai-completions", baseUrl: "http://127.0.0.1:19400/v1" };
const writes = [];
const originalWrite = process.stderr.write.bind(process.stderr);
process.stderr.write = (chunk) => { writes.push(String(chunk)); return true; };

try {
  // Disabled sessions export no ID: no header hook is installed.
  delete process.env.ALPHAAPOLLO_PI_CONVERSATION_ID;
  assert.equal((await load()).has("before_provider_headers"), false);
  assert.equal(routeConversation({}, gateway), false);

  process.env.ALPHAAPOLLO_PI_CONVERSATION_ID = "0123abcd";
  const send = (await load()).get("before_provider_headers");
  // The value replaces an operator-configured spelling instead of joining it.
  const headers = { Authorization: "Bearer key", "x-conversation-id": "operator" };
  send({ type: "before_provider_headers", headers }, { model: gateway });
  assert.deepEqual(headers, { Authorization: "Bearer key", "X-Conversation-ID": "0123abcd" });
  assert.deepEqual(writes, ["ALPHAAPOLLO_PI_CONVERSATION_HEADER:1\n"]);

  // OpenAI's own endpoints and non-Chat-Completions providers are left alone.
  for (const model of [
    { api: "openai-completions", baseUrl: "https://api.openai.com/v1" },
    { api: "openai-responses", baseUrl: "http://127.0.0.1:19400/v1" },
    { api: "openai-codex-responses", baseUrl: "https://chatgpt.com/backend-api" },
    undefined,
  ]) {
    const untouched = {};
    send({ type: "before_provider_headers", headers: untouched }, { model });
    assert.deepEqual(untouched, {});
  }
  assert.equal(writes.length, 1);
} finally {
  process.stderr.write = originalWrite;
}
