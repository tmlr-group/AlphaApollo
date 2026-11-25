import assert from "node:assert/strict";
import { chmodSync, mkdtempSync, readFileSync, realpathSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import loadExtension from "../../../../../alphaapollo/reasoning/agents/external/bridge/pi_extension.ts";

for (const key of Object.keys(process.env)) if (key.startsWith("ALPHAAPOLLO_")) delete process.env[key];
process.env.ALPHAAPOLLO_MCP_SERVERS = "{}";
const directory = realpathSync(mkdtempSync(join(tmpdir(), "pi-timing-")));
const auditPath = join(directory, "events.jsonl");
writeFileSync(auditPath, "");
chmodSync(auditPath, 0o600);

const load = async () => {
  const handlers = new Map();
  await loadExtension({
    on(name, handler) { handlers.set(name, [...(handlers.get(name) ?? []), handler]); },
    setActiveTools() {},
    sendUserMessage() {},
  });
  return (name, event) => { for (const handler of handlers.get(name) ?? []) handler(event, { abort() {} }); };
};
const records = () => readFileSync(auditPath, "utf8").split("\n").filter(Boolean).map((line) => JSON.parse(line));

// Off by default: an audited run gains no timing records.
process.env.ALPHAAPOLLO_PI_AUDIT_PATH = auditPath;
let emit = await load();
emit("message_start", { message: { role: "assistant" } });
emit("message_update", { assistantMessageEvent: { type: "thinking_delta", delta: "a" } });
emit("message_end", { message: { role: "assistant", content: [] } });
assert.equal(records().filter((r) => r.type === "alphaapollo_timing").length, 0);

process.env.ALPHAAPOLLO_PI_AUDIT_TIMING = "1";
emit = await load();
emit("message_start", { message: { role: "assistant" } });
emit("message_update", { assistantMessageEvent: { type: "thinking_delta", delta: "a" } });
emit("message_update", { assistantMessageEvent: { type: "thinking_delta", delta: "b" } });
emit("message_end", { message: { role: "assistant", content: [] } });
emit("tool_result", { toolCallId: "call-1", content: [], details: {} });
const timing = records().filter((r) => r.type === "alphaapollo_timing");
assert.deepEqual(timing.map((r) => r.point), ["first_delta", "reply_end", "tool_result"]);
assert.ok(timing.every((r) => Number.isFinite(r.at_ms)));
assert.equal(timing[2].toolCallId, "call-1");
