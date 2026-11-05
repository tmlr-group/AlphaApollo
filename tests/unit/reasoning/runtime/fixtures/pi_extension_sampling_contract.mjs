import assert from "node:assert/strict";
import loadExtension from "../../../../../alphaapollo/reasoning/agents/external/bridge/pi_extension.ts";

delete process.env.ALPHAAPOLLO_INITIAL_CONTENT_PATH;
delete process.env.ALPHAAPOLLO_PI_IMAGE_HISTORY_MESSAGES;
process.env.ALPHAAPOLLO_MCP_SERVERS = "{}";
const sampling = { temperature: 0, top_p: 1, seed: 7, max_tokens: 16384 };
process.env.ALPHAAPOLLO_PI_SAMPLING = JSON.stringify(sampling);
const handlers = new Map();
let aborted = false;
let activeTools;
const context = { model: { api: "openai-completions" }, abort() { aborted = true; } };
await loadExtension({
  on(name, handler) { handlers.set(name, handler); },
  setActiveTools(names) { activeTools = names; },
});
assert.deepEqual(await handlers.get("input")({}, context), { action: "continue" });
const payload = { model: "test", messages: [{ role: "user", content: "hi" }], temperature: 1, max_tokens: 20 };
const apply = handlers.get("before_provider_request");
const result = apply({ payload }, context);
assert.deepEqual(result, { ...payload, ...sampling });
assert.equal(payload.temperature, 1);
assert.equal(payload.max_tokens, 20);
assert.equal(aborted, false);
const alternative = apply({ payload: { max_completion_tokens: 20 } }, context);
assert.equal(alternative.max_completion_tokens, 16384);
assert.equal("max_tokens" in alternative, false);

context.model.api = "anthropic-messages";
assert.deepEqual(await handlers.get("input")({}, context), { action: "handled" });
assert.equal(aborted, true);
assert.deepEqual(activeTools, []);
assert.equal(process.exitCode, 1);
assert.equal(apply({ payload }, context), null);
process.exitCode = 0;
