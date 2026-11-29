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
// Pi calls every handler registered for an event (the bridge registers its own
// message_end, agent_end and session_compact hooks too); the first defined result counts.
const load = async () => {
  const registered = new Map();
  await loadExtension({
    on(name, handler) { registered.set(name, [...(registered.get(name) ?? []), handler]); },
    setActiveTools() {},
  });
  return {
    has: (name) => registered.has(name),
    get: (name) => (...args) => {
      const results = (registered.get(name) ?? []).map((handler) => handler(...args));
      const first = (values) => values.find((value) => value !== undefined);
      return results.some((value) => value instanceof Promise)
        ? Promise.all(results).then(first) : first(results);
    },
  };
};
// A second provider API: timing must work without the openai-completions request path.
let aborted = 0;
const context = { model: { api: "anthropic-messages" }, abort() { aborted += 1; } };
const payload = { model: "test", messages: [{ role: "user", content: "hi" }] };

try {
  // Reporting is opt-in: without the switch no request hook is installed.
  const silent = await load();
  assert.equal(silent.has("before_provider_request"), false);

  process.env.ALPHAAPOLLO_PI_REPORT_MODEL_CALLS = "1";
  const handlers = await load();
  // Timing alone installs no request-option guards and leaves compaction native.
  assert.equal(handlers.has("input"), false);
  const prepare = handlers.get("before_provider_request");
  const end = handlers.get("message_end");
  // The payload is left to Pi unchanged; only the call boundary is reported.
  assert.equal(prepare({ payload }, context), undefined);
  assert.deepEqual(markers(), ["ALPHAAPOLLO_MODEL_CALL:begin\n"]);
  prepare({ payload }, context);
  end({ message: { role: "user" } }, context);
  end({ message: { role: "toolResult" } }, context);
  assert.equal(markers().length, 1);
  end({ message: { role: "assistant", content: [] } }, context);
  end({ message: { role: "assistant", content: [] } }, context);
  assert.deepEqual(markers(), ["ALPHAAPOLLO_MODEL_CALL:begin\n", "ALPHAAPOLLO_MODEL_CALL:end\n"]);

  // Pi's native summarizer is bracketed by its compaction events and not replaced.
  assert.equal(await handlers.get("session_before_compact")({ preparation: {} }, context), undefined);
  handlers.get("session_compact")({}, context);
  // A failed summary emits no session_compact; the end of the run closes it.
  await handlers.get("session_before_compact")({ preparation: {} }, context);
  handlers.get("agent_end")({ messages: [] }, context);
  assert.deepEqual(markers().slice(2), [
    "ALPHAAPOLLO_MODEL_CALL:begin\n",
    "ALPHAAPOLLO_MODEL_CALL:end\n",
    "ALPHAAPOLLO_MODEL_CALL:begin\n",
    "ALPHAAPOLLO_MODEL_CALL:end\n",
  ]);

  // Shutdown closes a request whose response never completed.
  prepare({ payload }, context);
  await handlers.get("session_shutdown")({}, context);
  assert.deepEqual(markers().slice(6), [
    "ALPHAAPOLLO_MODEL_CALL:begin\n",
    "ALPHAAPOLLO_MODEL_CALL:end\n",
  ]);
  assert.equal(aborted, 0);
  assert.equal(writes.some((line) => line.startsWith("ALPHAAPOLLO_PI_SAMPLING_FAILURE:")), false);

  // With request options configured, the configured request path reports the call.
  process.env.ALPHAAPOLLO_PI_SAMPLING = JSON.stringify({ temperature: 0.5 });
  const configured = await load();
  const openai = { model: { api: "openai-completions" }, abort() { aborted += 1; } };
  assert.deepEqual(
    configured.get("before_provider_request")({ payload }, openai),
    { ...payload, temperature: 0.5 },
  );
  configured.get("message_end")({ message: { role: "assistant", content: [] } }, openai);
  assert.deepEqual(markers().slice(8), [
    "ALPHAAPOLLO_MODEL_CALL:begin\n",
    "ALPHAAPOLLO_MODEL_CALL:end\n",
  ]);
  delete process.env.ALPHAAPOLLO_PI_SAMPLING;
} finally {
  process.stderr.write = originalWrite;
}
