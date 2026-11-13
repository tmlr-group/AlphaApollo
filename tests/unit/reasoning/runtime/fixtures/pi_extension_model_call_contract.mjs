import assert from "node:assert/strict";
import loadExtension from "../../../../../alphaapollo/reasoning/agents/external/bridge/pi_extension.ts";

for (const key of [
  "ALPHAAPOLLO_INITIAL_CONTENT_PATH",
  "ALPHAAPOLLO_PI_IMAGE_HISTORY_MESSAGES",
  "ALPHAAPOLLO_PI_SAMPLING",
  "ALPHAAPOLLO_PI_CONTEXT_LIMIT",
  "ALPHAAPOLLO_PI_TOKENIZE_TIMEOUT_MS",
  "ALPHAAPOLLO_PI_AUDIT_PATH",
  "ALPHAAPOLLO_PI_REPORT_MODEL_CALLS",
]) delete process.env[key];
process.env.ALPHAAPOLLO_MCP_SERVERS = "{}";

const writes = [];
const originalWrite = process.stderr.write.bind(process.stderr);
process.stderr.write = (chunk) => { writes.push(String(chunk)); return true; };
const markers = () => writes.filter((line) => line.startsWith("ALPHAAPOLLO_MODEL_CALL:"));
const load = async () => {
  const handlers = new Map();
  await loadExtension({
    on(name, handler) { handlers.set(name, handler); },
    setActiveTools() {},
  });
  return handlers;
};
const context = { model: { api: "openai-completions" }, abort() {} };
const payload = { model: "test", messages: [{ role: "user", content: "hi" }] };

try {
  // Reporting is opt-in: without the switch no request or message hook is installed.
  const silent = await load();
  assert.equal(silent.has("before_provider_request"), false);
  assert.equal(silent.has("message_end"), false);

  process.env.ALPHAAPOLLO_PI_REPORT_MODEL_CALLS = "1";
  const handlers = await load();
  const prepare = handlers.get("before_provider_request");
  const end = handlers.get("message_end");
  // The payload is forwarded unchanged; only the call boundary is reported.
  assert.deepEqual(prepare({ payload }, context), payload);
  assert.deepEqual(markers(), ["ALPHAAPOLLO_MODEL_CALL:begin\n"]);
  prepare({ payload }, context);
  end({ message: { role: "user" } }, context);
  end({ message: { role: "toolResult" } }, context);
  assert.equal(markers().length, 1);
  end({ message: { role: "assistant" } }, context);
  end({ message: { role: "assistant" } }, context);
  assert.deepEqual(markers(), ["ALPHAAPOLLO_MODEL_CALL:begin\n", "ALPHAAPOLLO_MODEL_CALL:end\n"]);

  // Shutdown closes a request whose response never completed.
  prepare({ payload }, context);
  await handlers.get("session_shutdown")({}, context);
  assert.deepEqual(markers().slice(2), [
    "ALPHAAPOLLO_MODEL_CALL:begin\n",
    "ALPHAAPOLLO_MODEL_CALL:end\n",
  ]);
} finally {
  process.stderr.write = originalWrite;
}
