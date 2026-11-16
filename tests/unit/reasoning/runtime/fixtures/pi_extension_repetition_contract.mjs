import assert from "node:assert/strict";
import loadExtension, { isRepetitionLoop, repeatsVerbatim } from "../../../../../alphaapollo/reasoning/agents/external/bridge/pi_extension.ts";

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
  "ALPHAAPOLLO_PI_REPETITION_GUARD",
]) delete process.env[key];
process.env.ALPHAAPOLLO_MCP_SERVERS = "{}";

// Varied deliberation is not a loop; a block repeated verbatim is.
const varied = Array.from({ length: 900 }, (_, i) => `step${i} weighs option ${i * 7 % 13} against cost ${i}`).join(" ");
const loop = "Let me reconsider the plan for the watch and the basket again. ".repeat(200);
assert.equal(isRepetitionLoop(varied), false);
assert.equal(isRepetitionLoop(loop), true);
assert.equal(isRepetitionLoop("short text ".repeat(10)), false);
// A loop with a long period: each pass is varied, the passes are identical.
const passage = Array.from({ length: 700 }, (_, i) => `w${i}`).join(" ") + " ";
const longLoop = passage.repeat(5);
assert.equal(isRepetitionLoop(longLoop), false);
assert.equal(repeatsVerbatim(longLoop), true);
assert.equal(repeatsVerbatim(varied), false);
assert.equal(repeatsVerbatim(passage.repeat(2)), false);

const writes = [];
const originalWrite = process.stderr.write.bind(process.stderr);
process.stderr.write = (chunk) => { writes.push(String(chunk)); return true; };
const load = async () => {
  const handlers = new Map();
  const sent = [];
  await loadExtension({
    on(name, handler) { handlers.set(name, handler); },
    setActiveTools() {},
    sendUserMessage(content, options) { sent.push({ content, options }); },
  });
  return { handlers, sent };
};
let aborts = 0;
const context = { abort() { aborts += 1; } };
const state = (used) => [{
  type: "text",
  text: JSON.stringify({ content: JSON.stringify({
    environment_terminated: false, episode_steps_used: used, max_episode_steps: 1100,
  }), ok: true }),
}];
const delta = (text) => ({ assistantMessageEvent: { type: "thinking_delta", delta: text } });

try {
  // Opt-in: no guard handlers without the setting.
  process.env.ALPHAAPOLLO_PI_CONTINUE_LIMIT = "6";
  assert.equal((await load()).handlers.has("message_update"), false);

  process.env.ALPHAAPOLLO_PI_REPETITION_GUARD = "2000";
  const { handlers, sent } = await load();
  handlers.get("tool_result")({ toolCallId: "a", content: state(400), details: {} }, context);

  // Long but varied reasoning is left alone.
  handlers.get("message_start")({}, context);
  for (let i = 0; i < varied.length; i += 500) handlers.get("message_update")(delta(varied.slice(i, i + 500)), context);
  assert.equal(aborts, 0);

  // A loop is stopped once, then the run is continued with a decision request.
  handlers.get("message_start")({}, context);
  for (let i = 0; i < loop.length; i += 500) handlers.get("message_update")(delta(loop.slice(i, i + 500)), context);
  assert.equal(aborts, 1);
  assert.ok(writes.some((line) => line.startsWith("ALPHAAPOLLO_PI_REPETITION:")));
  handlers.get("agent_end")({ messages: [] }, context);
  assert.equal(sent.length, 1);
  assert.deepEqual(sent[0].options, { deliverAs: "followUp" });
  assert.match(sent[0].content, /repeating the same text/);
  assert.match(sent[0].content, /700 of 1100 simulator steps remain/);

  // A long-period loop is stopped too.
  handlers.get("message_start")({}, context);
  for (let i = 0; i < longLoop.length; i += 500) handlers.get("message_update")(delta(longLoop.slice(i, i + 500)), context);
  assert.equal(aborts, 2);
  handlers.get("agent_end")({ messages: [] }, context);
  assert.equal(sent.length, 2);

  // An ordinary run end without a stopped loop queues nothing.
  handlers.get("agent_end")({ messages: [] }, context);
  assert.equal(sent.length, 2);
} finally {
  process.stderr.write = originalWrite;
}
