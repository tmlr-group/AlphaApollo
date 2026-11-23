import assert from "node:assert/strict";
import {mkdtempSync, writeFileSync, readFileSync, symlinkSync, rmSync, realpathSync} from "node:fs";
import {tmpdir} from "node:os";
import {join} from "node:path";
import loadExtension, {fitContext} from "../../../../../alphaapollo/reasoning/agents/external/bridge/pi_extension.ts";

const originalFetch = globalThis.fetch;
let counted = {count: 99, max_model_len: 262144};
let status = 200;
const requests = [];
globalThis.fetch = async (url, options) => {
  requests.push({url: String(url), body: JSON.parse(options.body), headers: options.headers});
  return new Response(JSON.stringify(counted), {status});
};
const context = {
  model: {api: "openai-completions", contextWindow: 262144, baseUrl: "http://localhost:1234/v1", id: "fixture"},
  modelRegistry: {async getApiKeyAndHeaders() {return {ok: true, apiKey: "private-key", headers: {"X-Test": "yes"}};}},
  abort() {this.aborted = true;},
  sessionManager: {getEntries() {return [{type: "message", content: "native history"}];}},
};
const payload = {model: "fixture", max_tokens: 20, reasoning_effort: "xhigh",
  messages: [{role: "user", content: [{type: "image_url", image_url: {url: "data:image/png;base64,AAAA"}}]},
    {role: "assistant", content: "", reasoning_content: "retain reasoning", tool_calls: [{id: "c", function: {name: "vla_act", arguments: "{}"}}]}],
  tools: [{type: "function", function: {name: "vla_act", parameters: {type: "object"}}}],
  chat_template_kwargs: {enable_thinking: true}, mm_processor_kwargs: {size: 224}};
const original = JSON.stringify(payload);
try {
  let fitted = await fitContext(payload, context, 262144, "generation");
  assert.equal(fitted.payload.max_tokens, 262045);
  assert.equal(JSON.stringify(payload), original);
  assert.equal(requests[0].url, "http://localhost:1234/tokenize");
  assert.equal(requests[0].headers.get("Authorization"), "Bearer private-key");
  assert.deepEqual(requests[0].body.tools, payload.tools);
  assert.deepEqual(requests[0].body.messages[0], payload.messages[0]);
  assert.equal(requests[0].body.messages[1].reasoning, "retain reasoning");
  assert.deepEqual(requests[0].body.chat_template_kwargs, {enable_thinking: true, reasoning_effort: "xhigh", documents: null});
  assert.deepEqual(requests[0].body.mm_processor_kwargs, {size: 224});
  fitted = await fitContext(payload, context, 262144, "compaction");
  assert.equal(fitted.payload.max_tokens, 20);
  const alternative = {...payload, max_completion_tokens: 500000};
  delete alternative.max_tokens;
  fitted = await fitContext(alternative, context, 262144, "compaction");
  assert.equal(fitted.payload.max_completion_tokens, 262045);
  assert.equal("max_tokens" in fitted.payload, false);
  // A smaller server context, or a measured prompt that fills the context, still fails.
  for (const bad of [{count: 100, max_model_len: 8192}, {count: 262144, max_model_len: 262144}]) {
    counted = bad;
    await assert.rejects(fitContext(payload, context, 262144, "generation"));
  }
  // Count the prompt again (99): the estimates below start from this count.
  counted = {count: 99, max_model_len: 262144};
  await fitContext(payload, context, 262144, "generation");
  // A count the gateway could not give is estimated instead; the request goes on.
  for (const bad of [{count: 0, max_model_len: 262144}, {count: true, max_model_len: 262144},
    {count: 1.2, max_model_len: 262144}, null]) {
    counted = bad;
    fitted = await fitContext(payload, context, 262144, "generation");
    assert.equal(fitted.budget.tokenize_fallback, true);
    assert.equal(fitted.budget.tokenize_failure, "invalid count");
    assert.equal(fitted.payload.max_tokens, 262144 - fitted.budget.prompt_tokens);
  }
  counted = {count: 99, max_model_len: 262144};
  status = 503;
  fitted = await fitContext(payload, context, 262144, "generation");
  assert.equal(fitted.budget.tokenize_fallback, true);
  assert.equal(fitted.budget.tokenize_failure, "HTTP 503");
  assert.equal(fitted.budget.tokenize_attempts, 4);
  // The estimate starts from the last counted request (99) and errs high.
  assert.ok(fitted.budget.prompt_tokens >= 99);
  status = 200;
  for (const extra of [{truncate_prompt_tokens: 1}, {extra_body: {}}, {tool_choice: "required"}, {max_completion_tokens: 3}]) {
    const before = requests.length;
    await assert.rejects(fitContext({...payload, ...extra}, context, 262144, "generation"), /forbids/);
    assert.equal(requests.length, before);
  }
  await assert.rejects(fitContext(payload, {...context, model: {...context.model, contextWindow: 8192}}, 262144, "generation"), /matching/);

  for (const key of ["ALPHAAPOLLO_INITIAL_CONTENT_PATH", "ALPHAAPOLLO_PI_IMAGE_HISTORY_MESSAGES", "ALPHAAPOLLO_PI_SAMPLING", "ALPHAAPOLLO_PI_AUDIT_PATH"]) delete process.env[key];
  process.env.ALPHAAPOLLO_MCP_SERVERS = "{}";
  process.env.ALPHAAPOLLO_PI_CONTEXT_LIMIT = "262144";
  const handlers = new Map();
  const pi = {on(name, fn) {handlers.set(name, fn);}, setActiveTools() {}};
  await loadExtension(pi);
  assert.deepEqual(await handlers.get("input")({}, context), {action: "continue"});
  fitted = await handlers.get("before_provider_request")({payload}, context);
  assert.equal(fitted.max_tokens, 262045); // No sampling object is necessary.
  counted = {count: 99, max_model_len: 8192};
  assert.equal(await handlers.get("before_provider_request")({payload}, context), null);
  assert.equal(context.aborted, true);
  process.exitCode = 0;

  delete process.env.ALPHAAPOLLO_PI_CONTEXT_LIMIT;
  const directory = realpathSync(mkdtempSync(join(tmpdir(), "apollo-pi-audit-")));
  try {
    const file = join(directory, "events.jsonl");
    writeFileSync(file, "", {mode: 0o600});
    process.env.ALPHAAPOLLO_PI_AUDIT_PATH = file;
    handlers.clear();
    await loadExtension(pi);
    await handlers.get("input")({type: "input", text: "original task"}, context);
    await handlers.get("message_end")({type: "message_end", message: {text: "original message"}}, context);
    await handlers.get("tool_result")({type: "tool_result", toolCallId: "c", content: [{type: "image", mimeType: "image/png", data: "AAAA"}]}, context);
    await handlers.get("before_provider_request")({payload}, context);
    await handlers.get("session_shutdown")({}, context);
    const records = readFileSync(file, "utf8").trim().split("\n").map(JSON.parse);
    assert.deepEqual(records.map(r => r.type), ["input", "message_end", "tool_result", "provider_message", "provider_message", "provider_request", "session_snapshot"]);
    assert.equal(records[2].content[0].data, "AAAA");
    const objects = new Map(records.filter(r => r.type === "provider_message").map(r => [r.sha256, r.value]));
    const request = records.find(r => r.type === "provider_request");
    assert.equal(request.payload_encoding, "message-sha256-v1");
    assert.deepEqual({...request.payload, messages: request.payload.messages.map(ref => objects.get(ref.sha256))}, payload);
    const link = join(directory, "link");
    symlinkSync(file, link);
    process.env.ALPHAAPOLLO_PI_AUDIT_PATH = link;
    handlers.clear();
    await loadExtension(pi);
    assert.deepEqual(await handlers.get("input")({}, context), {action: "handled"});
    process.exitCode = 0;
  } finally {rmSync(directory, {recursive: true, force: true});}
} finally {
  globalThis.fetch = originalFetch;
  delete process.env.ALPHAAPOLLO_PI_CONTEXT_LIMIT;
  delete process.env.ALPHAAPOLLO_PI_AUDIT_PATH;
}
