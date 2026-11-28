import assert from "node:assert/strict";
import { createInterface } from "node:readline";
import { fileURLToPath, pathToFileURL } from "node:url";
import { dirname, resolve } from "node:path";

const contractPath = fileURLToPath(import.meta.url);
// Apollo's MCP projections. A bridge policy refusal carries its code itself; a tool's
// typed failure is a nonzero exit whose stderr JSON carries the tool's code.
const refusal = (code) => JSON.stringify({
  call_id: null, error: { attempted: false, code, message: "tool budget exhausted", stage: "policy" },
  ok: false, tool_id: null,
});
const toolFailure = (code, ok = false) => JSON.stringify({
  artifacts: [], call_id: "call-1", error: { attempted: true, code: "nonzero_exit", stage: "execute" },
  exit_code: 2, ok, status: "failed",
  stderr: JSON.stringify({ error: { code, details: { reason: "STATE call budget is exhausted" } } }),
  stdout: "", tool_id: "state_predict",
});

if (process.argv[2] === "--server") {
  // Bio-like MCP server: STATE has its own budget, the other tools still work.
  for await (const line of createInterface({ input: process.stdin })) {
    const request = JSON.parse(line);
    if (request.id === undefined) continue;
    let result;
    if (request.method === "initialize") {
      result = { protocolVersion: "2025-06-18", capabilities: {}, serverInfo: { name: "budget", version: "1" } };
    } else if (request.method === "tools/list") {
      const schema = { type: "object", properties: {} };
      result = { tools: ["state_predict", "artifact_get", "bounded", "flaky"].map((name) => ({ name, inputSchema: schema })) };
    } else if (request.params?.name === "state_predict") {
      result = { content: [{ type: "text", text: toolFailure("state_budget_exhausted") }], isError: true };
    } else if (request.params?.name === "artifact_get") {
      // A successful result that merely mentions the code never withdraws anything.
      result = { content: [{ type: "text", text: toolFailure("state_budget_exhausted", true) }], isError: false };
    } else if (request.params?.name === "bounded") {
      result = { content: [{ type: "text", text: refusal("tool_budget_exhausted") }], isError: true };
    } else {
      result = { content: [{ type: "text", text: toolFailure("backend_failure") }], isError: true };
    }
    process.stdout.write(`${JSON.stringify({ jsonrpc: "2.0", id: request.id, result })}\n`);
  }
} else {
  for (const key of [
    "ALPHAAPOLLO_INITIAL_CONTENT_PATH", "ALPHAAPOLLO_PI_IMAGE_HISTORY_MESSAGES", "ALPHAAPOLLO_PI_SAMPLING",
    "ALPHAAPOLLO_PI_CONTEXT_LIMIT", "ALPHAAPOLLO_PI_TOKENIZE_TIMEOUT_MS", "ALPHAAPOLLO_PI_AUDIT_PATH",
    "ALPHAAPOLLO_PI_REPORT_MODEL_CALLS", "ALPHAAPOLLO_PI_IDLE_LIMIT", "ALPHAAPOLLO_PI_MAX_TURNS",
  ]) delete process.env[key];
  const root = resolve(dirname(contractPath), "../../../../..");
  const { default: loadExtension, budgetRefusal } = await import(pathToFileURL(
    resolve(root, "alphaapollo/reasoning/agents/external/bridge/pi_extension.ts")).href);

  const writes = [];
  const originalWrite = process.stderr.write.bind(process.stderr);
  process.stderr.write = (chunk) => { writes.push(String(chunk)); return true; };
  const withdrawals = () => writes
    .filter((line) => line.startsWith("ALPHAAPOLLO_PI_TOOLS_WITHDRAWN:"))
    .map((line) => JSON.parse(line.slice("ALPHAAPOLLO_PI_TOOLS_WITHDRAWN:".length)));
  const continuations = () => writes
    .filter((line) => line.startsWith("ALPHAAPOLLO_PI_CONTINUATION:"))
    .map((line) => JSON.parse(line.slice("ALPHAAPOLLO_PI_CONTINUATION:".length)));

  // Pi runs every handler for an event; a before_provider_request result feeds the next one.
  const load = async (servers) => {
    process.env.ALPHAAPOLLO_MCP_SERVERS = JSON.stringify(servers);
    const handlers = new Map();
    const tools = new Map();
    const pi = {
      active: [],
      sent: [],
      on(name, handler) { handlers.set(name, [...(handlers.get(name) ?? []), handler]); },
      registerTool(tool) { tools.set(tool.name, tool); this.active.push(tool.name); },
      getActiveTools() { return [...this.active]; },
      setActiveTools(names) { this.active = [...names]; },
      sendUserMessage(content, options) { this.sent.push({ content, options }); },
    };
    await loadExtension(pi);
    const emit = async (name, event, context) => {
      let last;
      for (const handler of handlers.get(name) ?? []) last = (await handler(event, context)) ?? last;
      return last;
    };
    const request = async (payload, context) => {
      let current = payload;
      for (const handler of handlers.get("before_provider_request") ?? []) {
        current = (await handler({ payload: current }, context)) ?? current;
      }
      return current;
    };
    // One tool call through the real execute() and Pi's tool_result hook.
    const call = async (toolName, toolCallId, context) => {
      const result = await tools.get(toolName).execute(toolCallId, {});
      const replaced = await emit("tool_result", { toolName, toolCallId, input: {}, ...result }, context);
      return { ...result, ...(replaced ?? {}) };
    };
    const assistant = (...names) => ({
      message: { role: "assistant", stopReason: names.length ? "toolUse" : "stop",
        content: names.length ? names.map((name, i) => ({ type: "toolCall", id: `x${i}`, name, arguments: {} }))
          : [{ type: "text", text: "final" }] },
    });
    return { pi, handlers, emit, request, call, assistant, shutdown: () => emit("session_shutdown", {}, {}) };
  };
  const servers = { bio: { command: process.execPath, args: [contractPath, "--server"] } };
  let aborts = 0;
  const context = { model: { api: "openai-completions" }, abort() { aborts += 1; } };
  const emptyTools = { model: "m", messages: [], tools: [], tool_choice: "auto" };

  try {
    // Only an error payload that names a budget code counts.
    assert.equal(budgetRefusal([{ type: "text", text: toolFailure("state_budget_exhausted") }]), "tool");
    assert.equal(budgetRefusal([{ type: "text", text: refusal("budget_exhausted") }]), "server");
    assert.equal(budgetRefusal([{ type: "text", text: refusal("tool_budget_exhausted") }]), "server");
    assert.equal(budgetRefusal([{ type: "text", text: toolFailure("backend_failure") }]), undefined);
    // Each code counts only where its owner reports it.
    assert.equal(budgetRefusal([{ type: "text", text: refusal("state_budget_exhausted") }]), undefined);
    assert.equal(budgetRefusal([{ type: "text", text: toolFailure("tool_budget_exhausted") }]), undefined);
    assert.equal(budgetRefusal([{ type: "text", text: "state_budget_exhausted" }]), undefined);
    assert.equal(budgetRefusal(undefined), undefined);

    // Without a bridged server no request hook is installed.
    process.env.ALPHAAPOLLO_MCP_SERVERS = "{}";
    const bare = await load({});
    assert.equal(bare.handlers.has("before_provider_request"), false);

    process.env.ALPHAAPOLLO_PI_CONTINUE_LIMIT = "2";
    const bio = await load(servers);
    const all = ["state_predict", "artifact_get", "bounded", "flaky"];
    assert.deepEqual(bio.pi.active, all);

    // No budget signal: nothing changes, and an empty tools array is not touched.
    const failed = await bio.call("flaky", "a", context);
    assert.equal(failed.isError, true);
    assert.equal(failed.content.length, 1);
    const ok = await bio.call("artifact_get", "b", context);
    assert.notEqual(ok.isError, true);
    assert.deepEqual(bio.pi.active, all);
    assert.deepEqual(await bio.request(emptyTools, context), emptyTools);
    assert.equal(withdrawals().length, 0);

    // A spent STATE budget withdraws state_predict alone and tells the model so.
    const spent = await bio.call("state_predict", "c", context);
    assert.equal(spent.isError, true);
    assert.equal(spent.content.length, 2);
    assert.match(spent.content[1].text, /state_predict is withdrawn/);
    assert.deepEqual(bio.pi.active, ["artifact_get", "bounded", "flaky"]);
    assert.deepEqual(withdrawals().at(-1), {
      type: "alphaapollo_tools_withdrawn", reason: "tool_budget_spent", tool: "state_predict",
      withdrawn: ["state_predict"], remaining: ["artifact_get", "bounded", "flaky"],
    });
    // A sibling refusal from the same reply changes nothing more.
    assert.equal((await bio.call("state_predict", "d", context)).content.length, 1);
    assert.equal(withdrawals().length, 1);
    // Other tools stay usable.
    await bio.emit("message_end", bio.assistant("artifact_get"), context);
    assert.equal(bio.pi.active.length, 3);

    // Calling the withdrawn tool again withdraws every tool; the next request is text-only.
    await bio.emit("message_end", bio.assistant("state_predict"), context);
    assert.deepEqual(bio.pi.active, []);
    assert.equal(withdrawals().at(-1).reason, "withdrawn_tool_called");
    assert.deepEqual(bio.pi.sent.at(-1).options, { deliverAs: "steer" });
    assert.match(bio.pi.sent.at(-1).content, /No tools remain/);
    assert.deepEqual(await bio.request(emptyTools, context), { model: "m", messages: [] });
    const nonEmpty = { model: "m", messages: [], tools: [{ type: "function" }] };
    assert.deepEqual(await bio.request(nonEmpty, context), nonEmpty);
    const anthropic = { model: { api: "anthropic-messages" }, abort() {} };
    assert.deepEqual(await bio.request(emptyTools, anthropic), emptyTools);

    // The final text reply is not answered with a request for another tool call.
    const sentBefore = bio.pi.sent.length;
    await bio.emit("turn_end", bio.assistant(), context);
    assert.equal(bio.pi.sent.length, sentBefore);
    assert.equal(continuations().at(-1).skipped, "tools_withdrawn");

    // A tool call despite an offer of no tools ends the run instead of looping.
    assert.equal(aborts, 0);
    await bio.emit("message_end", bio.assistant("artifact_get"), context);
    assert.equal(aborts, 1);
    assert.equal(withdrawals().at(-1).reason, "tool_call_without_tools");
    await bio.shutdown();

    // The server's tool-call budget withdraws every tool at once.
    delete process.env.ALPHAAPOLLO_PI_CONTINUE_LIMIT;
    const bounded = await load(servers);
    const refused = await bounded.call("bounded", "e", context);
    assert.match(refused.content.at(-1).text, /No tools remain/);
    assert.deepEqual(bounded.pi.active, []);
    assert.deepEqual(withdrawals().at(-1).withdrawn, all);
    assert.equal(withdrawals().at(-1).reason, "server_budget_spent");
    await bounded.shutdown();
  } finally {
    process.stderr.write = originalWrite;
  }
}
