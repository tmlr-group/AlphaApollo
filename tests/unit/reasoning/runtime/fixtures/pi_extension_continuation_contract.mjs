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
]) delete process.env[key];
process.env.ALPHAAPOLLO_MCP_SERVERS = "{}";

const writes = [];
const originalWrite = process.stderr.write.bind(process.stderr);
process.stderr.write = (chunk) => { writes.push(String(chunk)); return true; };
const records = () => writes
  .filter((line) => line.startsWith("ALPHAAPOLLO_PI_CONTINUATION:"))
  .map((line) => JSON.parse(line.slice("ALPHAAPOLLO_PI_CONTINUATION:".length)));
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
const context = { abort() {} };
const state = (terminated, used, limit) => [{
  type: "text",
  text: JSON.stringify({ content: JSON.stringify({
    environment_terminated: terminated, episode_steps_used: used, max_episode_steps: limit,
  }), ok: true }),
}];
const silentTurn = (stopReason = "stop", content = [{ type: "thinking" }]) =>
  ({ message: { role: "assistant", stopReason, content } });
const toolTurn = { message: { role: "assistant", stopReason: "toolUse", content: [{ type: "toolCall" }] } };

try {
  // Opt-in: without a positive limit no turn hook is installed.
  assert.equal((await load()).handlers.has("turn_end"), false);
  process.env.ALPHAAPOLLO_PI_CONTINUE_LIMIT = "0";
  assert.equal((await load()).handlers.has("turn_end"), false);

  process.env.ALPHAAPOLLO_PI_CONTINUE_LIMIT = "2";
  const { handlers, sent } = await load();
  const turnEnd = handlers.get("turn_end");
  const toolResult = handlers.get("tool_result");

  // A turn that called a tool is never followed up.
  turnEnd(toolTurn, context);
  assert.equal(sent.length, 0);
  assert.equal(records().length, 0);

  // A live episode with steps left gets a text-only follow-up carrying the budget.
  toolResult({ toolCallId: "a", content: state(false, 456, 1100), details: {} }, context);
  turnEnd(silentTurn(), context);
  assert.equal(sent.length, 1);
  assert.deepEqual(sent[0].options, { deliverAs: "followUp" });
  assert.match(sent[0].content, /644 of 1100 simulator steps remain/);
  assert.equal(records().at(-1).sent, true);

  // The bound is on consecutive follow-ups and is recorded when reached.
  turnEnd(silentTurn(), context);
  turnEnd(silentTurn(), context);
  assert.equal(sent.length, 2);
  assert.equal(records().at(-1).skipped, "continuation_limit");

  // A tool that actually executed resets the bound.
  toolResult({ toolCallId: "b", content: state(false, 506, 1100), details: {} }, context);
  turnEnd(silentTurn("stop", [{ type: "thinking" }, { type: "text" }]), context);
  assert.equal(sent.length, 3);

  // Provider failures, a terminated environment and an exhausted step budget end the run.
  toolResult({ toolCallId: "c", content: state(false, 506, 1100), details: {} }, context);
  turnEnd(silentTurn("error"), context);
  assert.equal(records().at(-1).skipped, "provider_error");
  toolResult({ toolCallId: "d", content: state(false, 1100, 1100), details: {} }, context);
  turnEnd(silentTurn(), context);
  assert.equal(records().at(-1).skipped, "step_budget_exhausted");
  toolResult({ toolCallId: "e", content: state(true, 700, 1100), details: {} }, context);
  turnEnd(silentTurn(), context);
  assert.equal(records().at(-1).skipped, "environment_terminated");
  assert.equal(sent.length, 3);

  // A thinking-only reply whose billed output exceeds its reasoning lost its answer
  // in transit: the follow-up says so and asks for the decided call again.
  toolResult({ toolCallId: "f", content: state(false, 600, 1100), details: {} }, context);
  turnEnd({ message: { role: "assistant", stopReason: "stop", content: [{ type: "thinking" }],
    usage: { output: 7983, reasoning: 7336 } } }, context);
  assert.equal(sent.length, 4);
  assert.match(sent[3].content, /about 647 tokens/);
  assert.match(sent[3].content, /Re-issue the call you had decided on/);
  assert.equal(records().at(-1).lost_text_tokens, 647);

  // A small accounting gap is not treated as a lost answer.
  turnEnd({ message: { role: "assistant", stopReason: "stop", content: [{ type: "thinking" }],
    usage: { output: 1010, reasoning: 1000 } } }, context);
  assert.equal(sent.length, 5);
  assert.match(sent[4].content, /A reply without a tool call/);
  assert.match(sent[4].content, /fix a requirement of the task that is not met yet/);
  assert.equal(records().at(-1).lost_text_tokens, 0);

  // The RoboDojo default toolset's state block: steps_remaining and seconds_remaining,
  // then episode_ended or a recorded finish once the episode is over.
  const toolset = (fields) => [{
    type: "text", text: JSON.stringify({ content: JSON.stringify(fields), ok: true }),
  }];
  const second = await load();
  const turnEnd2 = second.handlers.get("turn_end");
  const toolResult2 = second.handlers.get("tool_result");
  toolResult2({ toolCallId: "t1", content: toolset({
    arms: {}, executed: true, stop_reason: "reached", steps_remaining: 206, seconds_remaining: 3832.4,
  }), details: {} }, context);
  turnEnd2(silentTurn("stop", [{ type: "text" }]), context);
  assert.equal(second.sent.length, 1);
  assert.match(second.sent[0].content, /206 control steps and 3832 seconds remain/);
  assert.equal(records().at(-1).episode_state.remaining, 206);
  assert.equal(records().at(-1).episode_state.terminated, false);
  toolResult2({ toolCallId: "t2", content: toolset({
    executed: true, steps_remaining: 0, seconds_remaining: 900,
  }), details: {} }, context);
  turnEnd2(silentTurn(), context);
  assert.equal(records().at(-1).skipped, "step_budget_exhausted");
  toolResult2({ toolCallId: "t3", content: toolset({
    executed: true, steps_remaining: 120, seconds_remaining: 900, episode_ended: true,
  }), details: {} }, context);
  turnEnd2(silentTurn(), context);
  assert.equal(records().at(-1).skipped, "environment_terminated");
  toolResult2({ toolCallId: "t4", content: toolset({
    finish: "recorded", steps_remaining: 120, seconds_remaining: 900,
  }), details: {} }, context);
  turnEnd2(silentTurn(), context);
  assert.equal(records().at(-1).skipped, "environment_terminated");
  assert.equal(second.sent.length, 1);
} finally {
  process.stderr.write = originalWrite;
}
