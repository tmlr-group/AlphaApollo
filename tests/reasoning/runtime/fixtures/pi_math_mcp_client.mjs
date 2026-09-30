// Exercise the real bundled Pi extension with a minimal, model-free host.
import assert from "node:assert/strict";
import { pathToFileURL } from "node:url";

const [extensionPath, command] = process.argv.slice(2);
const tools = new Map();
const hooks = new Map();
const { default: install } = await import(pathToFileURL(extensionPath).href);
await install({
  registerTool(tool) { tools.set(tool.name, tool); },
  on(name, callback) { hooks.set(name, callback); },
});
try {
  assert.deepEqual([...tools.keys()], ["bash"]);
  const tool = tools.get("bash");
  const result = await tool.execute("fixture-call", { command });
  process.stdout.write(JSON.stringify({
    catalog: [...tools.values()].map(({ name, description, parameters }) => ({
      name, description, inputSchema: parameters,
    })),
    result: { ...result, isError: false },
  }) + "\n");
} finally {
  await hooks.get("session_shutdown")?.();
}
