import assert from "node:assert/strict";
import { fileURLToPath, pathToFileURL } from "node:url";
import { dirname, resolve } from "node:path";

const root = resolve(dirname(fileURLToPath(import.meta.url)), "../../../../..");
const extension = resolve(root, "alphaapollo/reasoning/agents/external/bridge/pi_extension.ts");
const { default: load } = await import(pathToFileURL(extension).href);
const key = "ALPHAAPOLLO_PI_EXACT_SYSTEM_PROMPT";
const original = process.env[key];
try {
  for (const exact of [undefined, "Use only declared observations.\nKeep this exact text."]) {
    if (exact === undefined) delete process.env[key];
    else process.env[key] = exact;
    const handlers = [];
    await load({
      on(event, handler) { if (event === "before_agent_start") handlers.push(handler); },
      registerTool() {}, setActiveTools() {},
    });
    let systemPrompt = "Native prompt\nCurrent working directory: PRIVATE-HOST-CANARY";
    for (let turn = 0; turn < 2; turn++) {
      for (const handler of handlers) {
        const result = await handler({ systemPrompt }, {});
        if (result?.systemPrompt !== undefined) systemPrompt = result.systemPrompt;
      }
      assert.equal(systemPrompt, exact ?? "Native prompt\nCurrent working directory: PRIVATE-HOST-CANARY");
    }
  }
} finally {
  if (original === undefined) delete process.env[key];
  else process.env[key] = original;
}
