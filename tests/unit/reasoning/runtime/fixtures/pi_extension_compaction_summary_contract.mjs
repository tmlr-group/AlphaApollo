import assert from "node:assert/strict";
import {mkdtempSync, rmSync, writeFileSync} from "node:fs";
import {createServer} from "node:net";
import {tmpdir} from "node:os";
import {join} from "node:path";
import loadExtension from "../../../../../alphaapollo/reasoning/agents/external/bridge/pi_extension.ts";

for (const key of [
  "ALPHAAPOLLO_INITIAL_CONTENT_PATH",
  "ALPHAAPOLLO_PI_IMAGE_HISTORY_MESSAGES",
  "ALPHAAPOLLO_PI_SAMPLING",
  "ALPHAAPOLLO_PI_CONTEXT_LIMIT",
  "ALPHAAPOLLO_PI_TOKENIZE_TIMEOUT_MS",
  "ALPHAAPOLLO_PI_AUDIT_PATH",
]) delete process.env[key];
process.env.ALPHAAPOLLO_MCP_SERVERS = "{}";

const load = async () => {
  const handlers = new Map();
  await loadExtension({on(name, handler) { handlers.set(name, handler); }, setActiveTools() {}});
  return handlers;
};
const directory = mkdtempSync(join(tmpdir(), "pi-summary-"));
const original = process.cwd();
const received = [];
const server = createServer((socket) => {
  let buffer = "";
  socket.on("data", (chunk) => {
    buffer += chunk;
    if (buffer.includes("\n")) {
      received.push(JSON.parse(buffer.split("\n")[0]));
      socket.end(JSON.stringify({recorded: true}) + "\n");
    }
  });
});
await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
try {
  process.chdir(directory);
  const handlers = await load();
  const compact = handlers.get("session_compact");
  // Without the Runtime's endpoint file the summary is simply not sent.
  await compact({compactionEntry: {summary: "unsent"}}, {});
  assert.equal(received.length, 0);

  // An Environment without an episode workspace does not advertise summaries,
  // so no connection is made.
  const endpoint = {host: "127.0.0.1", port: server.address().port, token: "episode-token"};
  writeFileSync(".alphaapollo-environment.json", JSON.stringify(endpoint));
  await compact({compactionEntry: {summary: "not recorded here"}}, {});
  assert.equal(received.length, 0);

  writeFileSync(".alphaapollo-environment.json", JSON.stringify({...endpoint, compaction_summary: true}));
  await compact({compactionEntry: {summary: "## Done\nlocated the basket"}}, {});
  assert.deepEqual(received, [{
    token: "episode-token", method: "record_compaction_summary",
    summary: "## Done\nlocated the basket",
  }]);
  // Empty summaries and malformed events are ignored.
  await compact({compactionEntry: {summary: "  "}}, {});
  await compact({}, {});
  assert.equal(received.length, 1);
  // An unreachable Environment never blocks compaction.
  writeFileSync(".alphaapollo-environment.json", JSON.stringify({
    host: "127.0.0.1", port: 1, token: "t", compaction_summary: true,
  }));
  await compact({compactionEntry: {summary: "lost"}}, {});
} finally {
  process.chdir(original);
  server.close();
  rmSync(directory, {recursive: true, force: true});
}
