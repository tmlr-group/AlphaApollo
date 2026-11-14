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
  "ALPHAAPOLLO_PI_CONTINUE_LIMIT",
  "ALPHAAPOLLO_PI_IDLE_LIMIT",
]) delete process.env[key];
process.env.ALPHAAPOLLO_MCP_SERVERS = "{}";

const writes = [];
const originalWrite = process.stderr.write.bind(process.stderr);
process.stderr.write = (chunk) => { writes.push(String(chunk)); return true; };
const load = async () => {
  const handlers = new Map();
  const active = [];
  const sent = [];
  await loadExtension({
    on(name, handler) { handlers.set(name, handler); },
    setActiveTools(tools) { active.push(tools); },
    sendUserMessage(content, options) { sent.push({ content, options }); },
  });
  return { handlers, active, sent };
};
let aborts = 0;
const context = { abort() { aborts += 1; } };
const state = (used) => [{
  type: "text",
  text: JSON.stringify({ content: JSON.stringify({
    environment_terminated: false, episode_steps_used: used, max_episode_steps: 1050,
  }), ok: true }),
}];
const silentTurn = { message: { role: "assistant", stopReason: "stop", content: [{ type: "text" }] } };

try {
  process.env.ALPHAAPOLLO_PI_CONTINUE_LIMIT = "2";
  process.env.ALPHAAPOLLO_PI_IDLE_LIMIT = "3";
  const { handlers, active, sent } = await load();
  const toolResult = handlers.get("tool_result");
  const turnEnd = handlers.get("turn_end");

  // A result that advanced the episode resets the count.
  toolResult({ toolCallId: "a", content: state(1044), details: {} }, context);
  toolResult({ toolCallId: "b", content: state(1044), details: {} }, context);
  toolResult({ toolCallId: "c", content: state(1044), details: {} }, context);
  assert.equal(aborts, 0);
  toolResult({ toolCallId: "d", content: state(1046), details: {} }, context);
  toolResult({ toolCallId: "e", content: state(1046), details: {} }, context);
  toolResult({ toolCallId: "f", content: state(1046), details: {} }, context);
  assert.equal(aborts, 0);

  // Three consecutive results without a simulator step end the run once. The
  // tools stay registered: an empty tools array is rejected by the provider.
  toolResult({ toolCallId: "g", content: state(1046), details: {} }, context);
  assert.equal(aborts, 1);
  assert.equal(active.length, 0);
  assert.ok(writes.some((line) => line.startsWith("ALPHAAPOLLO_PI_IDLE_LIMIT:")));
  toolResult({ toolCallId: "h", content: state(1046), details: {} }, context);
  assert.equal(aborts, 1);

  // No continuation is queued after the limit.
  turnEnd(silentTurn, context);
  assert.equal(sent.length, 0);
  const last = writes.filter((line) => line.startsWith("ALPHAAPOLLO_PI_CONTINUATION:")).at(-1);
  assert.equal(JSON.parse(last.slice("ALPHAAPOLLO_PI_CONTINUATION:".length)).skipped, "idle_limit");
} finally {
  process.stderr.write = originalWrite;
}
