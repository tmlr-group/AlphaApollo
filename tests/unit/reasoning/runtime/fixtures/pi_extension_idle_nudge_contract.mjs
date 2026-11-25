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
  "ALPHAAPOLLO_PI_IDLE_NUDGE",
]) delete process.env[key];
process.env.ALPHAAPOLLO_MCP_SERVERS = "{}";

const writes = [];
const originalWrite = process.stderr.write.bind(process.stderr);
process.stderr.write = (chunk) => { writes.push(String(chunk)); return true; };
let aborts = 0;
const context = { abort() { aborts += 1; } };
const state = (used) => [{
  type: "text",
  text: JSON.stringify({ content: JSON.stringify({
    environment_terminated: false, episode_steps_used: used, max_episode_steps: 1050,
  }), ok: true }),
}];

try {
  // f434m T3 l0: the planner declared the task done and repeated read-only checks
  // until the idle limit, with 368 steps unused. Halfway to the limit it is told,
  // once per idle streak and while the run goes on, that nothing has changed.
  process.env.ALPHAAPOLLO_PI_IDLE_LIMIT = "4";
  process.env.ALPHAAPOLLO_PI_IDLE_NUDGE = "2";
  const handlers = new Map();
  const sent = [];
  await loadExtension({
    on(name, handler) { handlers.set(name, handler); },
    setActiveTools() {},
    sendUserMessage(content, options) { sent.push({ content, options }); },
  });
  const toolResult = handlers.get("tool_result");

  toolResult({ toolCallId: "a", content: state(682), details: {} }, context);
  toolResult({ toolCallId: "b", content: state(682), details: {} }, context);
  assert.equal(sent.length, 0);
  toolResult({ toolCallId: "c", content: state(682), details: {} }, context);
  assert.equal(sent.length, 1);
  assert.equal(sent[0].options.deliverAs, "steer");
  assert.match(sent[0].content, /368 of 1050 simulator steps remain/);
  assert.match(sent[0].content, /not achieved/);
  assert.equal(aborts, 0);
  assert.ok(writes.some((line) => line.startsWith("ALPHAAPOLLO_PI_IDLE_NUDGE:")));

  // Once per streak; a step resets it, and a new streak is told again.
  toolResult({ toolCallId: "d", content: state(682), details: {} }, context);
  assert.equal(sent.length, 1);
  toolResult({ toolCallId: "e", content: state(700), details: {} }, context);
  toolResult({ toolCallId: "f", content: state(700), details: {} }, context);
  toolResult({ toolCallId: "g", content: state(700), details: {} }, context);
  assert.equal(sent.length, 2);
  assert.equal(aborts, 0);

  // The limit still ends the run.
  toolResult({ toolCallId: "h", content: state(700), details: {} }, context);
  toolResult({ toolCallId: "i", content: state(700), details: {} }, context);
  assert.equal(aborts, 1);

  // The RoboDojo default toolset reports the steps that remain instead of the steps
  // used: its results count the same way (qw3: one workspace command sent five turns
  // running at step 0 was never counted).
  const remaining = (steps) => [{
    type: "text",
    text: JSON.stringify({ content: JSON.stringify({
      result: "same answer", steps_remaining: steps, seconds_remaining: 5000,
    }), ok: true }),
  }];
  const laterHandlers = new Map();
  const laterSent = [];
  let laterAborts = 0;
  const laterContext = { abort() { laterAborts += 1; } };
  await loadExtension({
    on(name, handler) { laterHandlers.get(name) ?? laterHandlers.set(name, handler); },
    setActiveTools() {},
    sendUserMessage(content, options) { laterSent.push({ content, options }); },
  });
  const later = laterHandlers.get("tool_result");
  later({ toolCallId: "a", content: remaining(1050), details: {} }, laterContext);
  later({ toolCallId: "b", content: remaining(1050), details: {} }, laterContext);
  assert.equal(laterSent.length, 0);
  later({ toolCallId: "c", content: remaining(1050), details: {} }, laterContext);
  assert.equal(laterSent.length, 1);
  assert.match(laterSent[0].content, /1050 control steps and 5000 seconds remain/);
  // A call that used steps ends the streak.
  later({ toolCallId: "d", content: remaining(970), details: {} }, laterContext);
  later({ toolCallId: "e", content: remaining(970), details: {} }, laterContext);
  assert.equal(laterSent.length, 1);
  assert.equal(laterAborts, 0);
  later({ toolCallId: "f", content: remaining(970), details: {} }, laterContext);
  later({ toolCallId: "g", content: remaining(970), details: {} }, laterContext);
  later({ toolCallId: "h", content: remaining(970), details: {} }, laterContext);
  assert.equal(laterSent.length, 2);
  assert.equal(laterAborts, 1);

  // After the episode has ended, further results are not idle: no nudge, no abort.
  const ended = (steps) => [{
    type: "text",
    text: JSON.stringify({ content: JSON.stringify({
      result: "same answer", steps_remaining: steps, seconds_remaining: 4000, episode_ended: true,
    }), ok: true }),
  }];
  const endHandlers = new Map();
  const endSent = [];
  let endAborts = 0;
  const endContext = { abort() { endAborts += 1; } };
  await loadExtension({
    on(name, handler) { endHandlers.get(name) ?? endHandlers.set(name, handler); },
    setActiveTools() {},
    sendUserMessage(content, options) { endSent.push({ content, options }); },
  });
  const afterEnd = endHandlers.get("tool_result");
  for (const id of ["a", "b", "c", "d", "e", "f"]) {
    afterEnd({ toolCallId: id, content: ended(0), details: {} }, endContext);
  }
  assert.equal(endSent.length, 0);
  assert.equal(endAborts, 0);

  // A zero-step finish after read-only checks: the finish result is not idle either.
  const finishHandlers = new Map();
  const finishSent = [];
  let finishAborts = 0;
  const finishContext = { abort() { finishAborts += 1; } };
  await loadExtension({
    on(name, handler) { finishHandlers.get(name) ?? finishHandlers.set(name, handler); },
    setActiveTools() {},
    sendUserMessage(content, options) { finishSent.push({ content, options }); },
  });
  const beforeFinish = finishHandlers.get("tool_result");
  beforeFinish({ toolCallId: "a", content: remaining(400), details: {} }, finishContext);
  beforeFinish({ toolCallId: "b", content: remaining(400), details: {} }, finishContext);
  const finished = [{
    type: "text",
    text: JSON.stringify({ content: JSON.stringify({
      finish: "recorded", steps_remaining: 400, seconds_remaining: 3000,
    }), ok: true }),
  }];
  beforeFinish({ toolCallId: "c", content: finished, details: {} }, finishContext);
  beforeFinish({ toolCallId: "d", content: finished, details: {} }, finishContext);
  assert.equal(finishSent.length, 0);
  assert.equal(finishAborts, 0);

  // Workspace tools count only when they repeat a call of the same streak (qs2: a
  // planning phase at step 0 reached the limit and ended the episode before its first
  // step); robot tools that change nothing count as before.
  const planHandlers = new Map();
  const planSent = [];
  let planAborts = 0;
  const planContext = { abort() { planAborts += 1; } };
  await loadExtension({
    on(name, handler) { planHandlers.get(name) ?? planHandlers.set(name, handler); },
    setActiveTools() {},
    sendUserMessage(content, options) { planSent.push({ content, options }); },
  });
  const plan = planHandlers.get("tool_result");
  const call = (id, toolName, input, steps = 1050) =>
    plan({ toolCallId: id, toolName, input, content: remaining(steps), details: {} }, planContext);
  for (let n = 0; n < 6; n += 1) call(`p${n}`, "bash", { command: `python3 reach.py --point ${n}` });
  call("w", "write", { path: "notes/plan.md", content: "plan" });
  call("r", "read", { path: "skills/stacking/SKILL.md" });
  assert.equal(planSent.length, 0);
  // Robot calls that change nothing count (the nudge comes at two, the limit is four).
  call("q1", "pick_place", { place: { x: 0.1 } });
  assert.equal(planSent.length, 0);
  call("q2", "locate_objects", {});
  assert.equal(planSent.length, 1);
  // The same command again counts: three of four.
  call("p0again", "bash", { command: "python3 reach.py --point 0" });
  assert.equal(planAborts, 0);
  // A step clears the streak: the same command is new again and not counted.
  call("go", "pick_place", { place: { x: 0.2 } }, 990);
  call("p0third", "bash", { command: "python3 reach.py --point 0" }, 990);
  call("q3", "locate_objects", {}, 990);
  assert.equal(planSent.length, 1);
  call("q4", "locate_objects", {}, 990);
  assert.equal(planSent.length, 2);
  assert.equal(planAborts, 0);
  // Repeating the same command keeps counting up to the limit.
  call("p0fourth", "bash", { command: "python3 reach.py --point 0" }, 990);
  call("p0fifth", "bash", { command: "python3 reach.py --point 0" }, 990);
  assert.equal(planAborts, 1);
} finally {
  process.stderr.write = originalWrite;
}
