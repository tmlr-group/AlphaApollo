import assert from "node:assert/strict";
import {createServer} from "node:http";
import {fitContext} from "../../../../../alphaapollo/reasoning/agents/external/bridge/pi_extension.ts";

// A rate-limited or failing count is retried a bounded number of times; a client
// error is not retried. Real HTTP, no model or GPU.
let replies = [];
let requests = 0;
const server = createServer((request, response) => {
  request.resume();
  request.on("end", () => {
    requests += 1;
    const status = replies.shift() ?? 200;
    response.writeHead(status, {"Content-Type": "application/json", "Retry-After": "0.01"});
    response.end(status === 200 ? JSON.stringify({count: 23, max_model_len: 262144}) : "{}");
  });
});
await new Promise(resolve => server.listen(0, "127.0.0.1", resolve));
const context = {
  model: {api: "openai-completions", contextWindow: 262144,
    baseUrl: `http://127.0.0.1:${server.address().port}/v1`, id: "fixture"},
  modelRegistry: {async getApiKeyAndHeaders() {return {ok: true, apiKey: "local"};}},
};
const payload = {model: "fixture", max_tokens: 20, messages: [{role: "user", content: "count me"}]};
const writes = [];
const originalWrite = process.stderr.write;
process.stderr.write = chunk => {writes.push(String(chunk)); return true;};
try {
  replies = [429, 503];
  requests = 0;
  const fitted = await fitContext(payload, context, 262144, "generation", undefined, 1000);
  assert.equal(fitted.budget.prompt_tokens, 23);
  assert.equal(requests, 3);
  const retries = writes.filter(line => line.startsWith("ALPHAAPOLLO_PI_TOKENIZE_RETRY:"));
  assert.deepEqual(retries.map(line => JSON.parse(line.split(":").slice(1).join(":")).failure),
    ["HTTP 429", "HTTP 503"]);

  replies = [429, 429, 429, 429];
  requests = 0;
  await assert.rejects(fitContext(payload, context, 262144, "generation", undefined, 1000),
    /context_limit tokenize failed: HTTP 429/);
  assert.equal(requests, 4);

  replies = [400];
  requests = 0;
  await assert.rejects(fitContext(payload, context, 262144, "generation", undefined, 1000),
    /context_limit tokenize failed: HTTP 400/);
  assert.equal(requests, 1);
  process.exitCode = 0;
} finally {
  process.stderr.write = originalWrite;
  server.closeAllConnections();
  await new Promise(resolve => server.close(resolve));
}
