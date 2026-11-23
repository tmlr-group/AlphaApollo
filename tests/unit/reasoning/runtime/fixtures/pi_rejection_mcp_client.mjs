// Model-free Pi SDK integration: validation, extension, MCP and Environment.
import assert from "node:assert/strict";
import { pathToFileURL } from "node:url";

const [extensionPath, agentLoopPath] = process.argv.slice(2);
const { default: install } = await import(pathToFileURL(extensionPath).href);
const { runAgentLoop } = await import(pathToFileURL(agentLoopPath).href);
const tools = [];
const hooks = new Map();
const controller = new AbortController();
const context = { abort: () => controller.abort(), signal: controller.signal };
await install({
  registerTool(tool) { tools.push(tool); },
  on(name, callback) {
    const list = hooks.get(name) ?? [];
    list.push(callback);
    hooks.set(name, list);
  },
  setActiveTools() {},
});
try {
  assert.equal(tools[0].executionMode, "sequential");
  assert.deepEqual(tools[0].parameters.properties.instruction.enum, ["pick the red cube"]);
  let requestIndex = 0;
  const stream = async () => {
    const content = requestIndex++ === 0 ? [
      { type: "toolCall", id: "bad", name: "vla_act", arguments: { instruction: "wrong subgoal" } },
      { type: "toolCall", id: "ungranted", name: "ls", arguments: { path: "/workspace" } },
      { type: "toolCall", id: "good", name: "vla_act", arguments: { instruction: "pick the red cube" } },
    ] : [{ type: "text", text: "Finished." }];
    const message = {
      role: "assistant", content, api: "openai-completions", provider: "fixture", model: "fixture",
      stopReason: requestIndex === 1 ? "toolUse" : "stop", timestamp: Date.now(),
      usage: { input: 1, output: 1, cacheRead: 0, cacheWrite: 0, totalTokens: 2,
        cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } },
    };
    return {
      async *[Symbol.asyncIterator]() { yield { type: "done", reason: message.stopReason, message }; },
      async result() { return message; },
    };
  };
  await runAgentLoop(
    [{ role: "user", content: "Perform the task.", timestamp: Date.now() }],
    { systemPrompt: "Use the tools.", messages: [], tools },
    { model: { provider: "fixture" }, convertToLlm: (messages) => messages,
      afterToolCall: async ({ toolCall, args, result, isError }) => {
        let replacement;
        for (const hook of hooks.get("tool_result") ?? []) {
          replacement = await hook({ toolCallId: toolCall.id, toolName: toolCall.name,
            input: args, ...result, isError }, context) ?? replacement;
        }
        return replacement;
      },
    },
    async (event) => {
      for (const hook of hooks.get(event.type) ?? []) await hook(event, context);
      process.stdout.write(JSON.stringify(event) + "\n");
    },
    controller.signal, stream,
  );
  assert.equal(controller.signal.aborted, false);
} finally {
  for (const hook of hooks.get("session_shutdown") ?? []) await hook({}, context);
}
