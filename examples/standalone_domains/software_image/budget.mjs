// Immutable, task-only Pi guard. The image root is read-only during execution.
import { writeSync } from "node:fs";

export function installBudget(pi, { emit, stop } = {
  emit: (record) => writeSync(2, `APOLLO_SOFTWARE_BUDGET:${JSON.stringify(record)}\n`),
  stop: () => process.exit(73),
}) {
  let requests = 0;
  let tools = 0;
  let stopped = false;
  function reject(reason) {
    stopped = true;
    emit({ type: "denied", reason, requests, tools });
    stop();
    throw new Error(reason); // A test/injected stop must fail closed as well.
  }
  pi.on("before_provider_request", (event) => {
    if (stopped || requests >= 12) return reject("model request limit");
    const payload = event.payload;
    if (!payload || typeof payload !== "object" || Array.isArray(payload)) {
      return reject("invalid provider payload");
    }
    requests += 1;
    emit({ type: "request", requests });
    const result = { ...payload, temperature: 0, top_p: 1, seed: 0,
      stream: true, max_tokens: 1024, chat_template_kwargs: { enable_thinking: false } };
    delete result.max_completion_tokens;
    return result;
  });
  pi.on("tool_call", (event) => {
    if (stopped || tools >= 32) return reject("native tool limit");
    tools += 1;
    emit({ type: "tool", tools, toolCallId: event.toolCallId, toolName: event.toolName });
  });
  pi.on("session_before_compact", () => reject("compaction is outside the task budget"));
  return { counts: () => ({ requests, tools, stopped }) };
}

export default function (pi) { installBudget(pi); }
