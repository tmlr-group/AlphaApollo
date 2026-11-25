import assert from "node:assert/strict";
import { mkdtemp, realpath, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import loadExtension, {
  ImageWindow,
} from "../../../../../alphaapollo/reasoning/agents/external/bridge/pi_extension.ts";

const OMITTED = "[earlier image content omitted]";
const image = { type: "image", data: "aW1hZ2U=", mimeType: "image/jpeg" };
const initial = {
  role: "custom",
  customType: "alphaapollo-initial-observation",
  content: [{ type: "text", text: "step 0" }, image],
};
const call = (id) => ({ role: "assistant", content: [{ type: "toolCall", id, name: "move", arguments: {} }] });
const result = (id) => ({
  role: "toolResult",
  toolCallId: id,
  toolName: "move",
  content: [{ type: "text", text: `result ${id}` }, image],
});
const stripped = (message) => ({
  ...message,
  content: [...message.content.filter((block) => block.type !== "image"), { type: "text", text: OMITTED }],
});
const imagesOf = (messages) =>
  messages.flatMap((message, index) =>
    Array.isArray(message.content) && message.content.some((block) => block.type === "image") ? [index] : [],
  );

// The conversation after n tool calls, as the context hook sees it after restoring:
// the initial observation and the newest `restored` tool results carry their images,
// older results are already pixel-free in Pi's canonical state.
function conversation(n, restored = Infinity) {
  const messages = [{ role: "user", content: [{ type: "text", text: "task" }] }, initial];
  for (let i = 1; i <= n; i += 1) {
    messages.push(call(`c${i}`), n - i < restored ? result(`c${i}`) : stripped(result(`c${i}`)));
  }
  return messages;
}

// slack 0: the `keep` most recent image-bearing messages on every call (the old behaviour).
{
  const window = new ImageWindow(2);
  assert.equal(window.capacity, 2);
  for (let n = 0; n <= 6; n += 1) {
    const messages = conversation(n);
    const out = window.apply(messages);
    const withImages = imagesOf(messages);
    assert.deepEqual(imagesOf(out), withImages.slice(-2), `slack 0, call ${n}`);
    for (const index of withImages.slice(0, -2)) assert.deepEqual(out[index], stripped(messages[index]));
  }
}

// slack 3: append-only between drops; drops back to `keep` once it holds more than keep + slack.
{
  const window = new ImageWindow(2, 3);
  assert.equal(window.capacity, 6);
  const counts = [];
  let previous;
  let drops = 0;
  for (let n = 0; n <= 14; n += 1) {
    const out = window.apply(conversation(n));
    counts.push(imagesOf(out).length);
    if (previous !== undefined) {
      const appendOnly = previous.every((message, index) => JSON.stringify(message) === JSON.stringify(out[index]));
      if (!appendOnly) drops += 1;
      // The request changes inside only on the call that drops back to `keep`.
      assert.equal(appendOnly, counts.at(-1) === counts.at(-2) + 1, `call ${n}`);
    }
    previous = out;
  }
  // initial + c1..c4 = 5 kept, c5 makes 6 > 5: back to c4, c5; then c6..c8 grow it to 5 again, ...
  assert.deepEqual(counts, [1, 2, 3, 4, 5, 2, 3, 4, 5, 2, 3, 4, 5, 2, 3]);
  assert.equal(drops, 3);
  // A message dropped from the window never regains its images, even while still restored.
  const out = window.apply(conversation(14));
  assert.deepEqual(imagesOf(out).map((index) => out[index].toolCallId), ["c12", "c13", "c14"]);
  assert.deepEqual(out[1], stripped(initial));
}

// The same with Pi's real restore: only the newest `capacity` results still have their
// images. The window must keep dropping back to `keep` (not slide by one per call), and
// stripping a result that later leaves the buffer must not change the request.
{
  const window = new ImageWindow(2, 6);
  assert.equal(window.capacity, 9);
  let previous;
  const counts = [];
  const misses = [];
  for (let n = 0; n <= 40; n += 1) {
    const out = window.apply(conversation(n, window.capacity));
    counts.push(imagesOf(out).length);
    if (previous !== undefined && !previous.every((m, i) => JSON.stringify(m) === JSON.stringify(out[i]))) {
      misses.push(n);
    }
    previous = out;
  }
  assert.deepEqual(misses, [8, 15, 22, 29, 36]);
  assert.ok(counts.slice(8).every((count) => count >= 2 && count <= 8));
  assert.equal(Math.max(...counts), 8);
}
// slack 0 keeps its old buffer size and still gives the newest `keep` on every call.
{
  const window = new ImageWindow(2, 0);
  assert.equal(window.capacity, 2);
  for (let n = 0; n <= 10; n += 1) {
    const messages = conversation(n, window.capacity);
    assert.deepEqual(imagesOf(window.apply(messages)), imagesOf(messages).slice(-2));
  }
}

// Messages that disappear (compaction) leave the window; the rest keep their places.
{
  const window = new ImageWindow(2, 2);
  window.apply(conversation(3));
  const compacted = [{ role: "user", content: [{ type: "text", text: "summary" }] }, call("c3"), result("c3"), call("c4"), result("c4")];
  const out = window.apply(compacted);
  assert.deepEqual(imagesOf(out), [2, 4]);
}

// slack 0 stays stateless like the original windowImageHistory: duplicate customType,
// shorter/rolled-back history, and a post-compaction user image at index 0.
{
  const window = new ImageWindow(1, 0);
  const dupCustom = [
    { role: "custom", customType: "note", content: [{ type: "text", text: "a" }, image] },
    { role: "custom", customType: "note", content: [{ type: "text", text: "b" }, image] },
  ];
  assert.deepEqual(imagesOf(window.apply(dupCustom)), [1]);

  const user0 = { role: "user", content: [{ type: "text", text: "u1" }, image] };
  assert.deepEqual(imagesOf(window.apply([user0, result("c1")])), [1]);
  // After compaction a new user image at index 0 is not poisoned by earlier calls.
  const user0After = { role: "user", content: [{ type: "text", text: "u2" }, image] };
  assert.deepEqual(imagesOf(window.apply([user0After])), [0]);
  // A rolled-back/shorter call still keeps the newest `keep`.
  const window2 = new ImageWindow(2, 0);
  window2.apply([initial, result("c1"), result("c2")]);
  assert.deepEqual(imagesOf(window2.apply([initial, result("c1")])), [0, 1]);
}

// Retries calling context repeatedly on the same turn (both non-drop and drop) are idempotent.
{
  const window = new ImageWindow(2, 2);
  for (let n = 0; n <= 8; n += 1) {
    const messages = conversation(n, window.capacity);
    const first = window.apply(messages);
    const second = window.apply(messages);
    assert.deepEqual(second, first, `idempotent retry at call ${n}`);
  }
}

// End-to-end through loadExtension: env validation and real tool_result + context hooks
// over a mixed sequence (0-image, 1-image, 2-image, parallel calls, retries, compaction).
{
  const load = async ({ keep, slack, initialContentPath } = {}) => {
    process.env.ALPHAAPOLLO_MCP_SERVERS = JSON.stringify({});
    if (initialContentPath === undefined) delete process.env.ALPHAAPOLLO_INITIAL_CONTENT_PATH;
    else process.env.ALPHAAPOLLO_INITIAL_CONTENT_PATH = initialContentPath;
    if (keep === undefined) delete process.env.ALPHAAPOLLO_PI_IMAGE_HISTORY_MESSAGES;
    else process.env.ALPHAAPOLLO_PI_IMAGE_HISTORY_MESSAGES = String(keep);
    if (slack === undefined) delete process.env.ALPHAAPOLLO_PI_IMAGE_HISTORY_SLACK;
    else process.env.ALPHAAPOLLO_PI_IMAGE_HISTORY_SLACK = String(slack);
    const handlers = new Map();
    await loadExtension({
      registerTool() {},
      on(event, handler) {
        handlers.set(event, handler);
      },
      setActiveTools() {},
    });
    return handlers;
  };

  for (const bad of ["", "   ", "-1", "1.5", "abc", String(2 ** 53)]) {
    await assert.rejects(load({ keep: "2", slack: bad }), /non-negative integer/);
  }
  await assert.rejects(load({ slack: "0" }), /requires ALPHAAPOLLO_PI_IMAGE_HISTORY_MESSAGES/);
  await assert.rejects(load({ slack: "6" }), /requires ALPHAAPOLLO_PI_IMAGE_HISTORY_MESSAGES/);

  const cwd = await realpath(await mkdtemp(join(tmpdir(), "alphaapollo-pi-img-win-")));
  try {
    const img2 = { type: "image", data: "aW1hZ2Uy", mimeType: "image/jpeg" };
    const sidecar = join(cwd, "initial.json");
    await writeFile(
      sidecar,
      JSON.stringify({ version: 1, content: [{ type: "text", text: "step 0" }, image, img2] }),
    );
    const handlers = await load({ keep: 2, slack: 6, initialContentPath: sidecar });
    const ctx = { cwd, abort: () => assert.fail("normal image window must not abort") };
    assert.deepEqual(await handlers.get("input")({}, ctx), { action: "continue" });
    const injected = handlers.get("before_agent_start")({}, ctx);
    const canonical = [
      { role: "user", content: [{ type: "text", text: "task" }] },
      {
        role: "custom",
        customType: "alphaapollo-initial-observation",
        content: injected.message.content,
        details: injected.message.details,
      },
    ];
    let previous;
    let drops = 0;
    for (let turn = 1; turn <= 55; turn += 1) {
      let compacted = false;
      if (turn === 30) {
        const tail = canonical.slice(-6);
        canonical.length = 0;
        canonical.push({ role: "user", content: [{ type: "text", text: "summary" }] }, ...tail);
        compacted = true;
      }
      const out = handlers.get("context")({ messages: canonical }, ctx).messages;
      assert.deepEqual(
        handlers.get("context")({ messages: canonical }, ctx).messages,
        out,
        `context hook retry idempotency at turn ${turn}`,
      );
      const count = imagesOf(out).length;
      assert.ok(count >= 1 && count <= 8, `unexpected image count ${count} at turn ${turn}`);
      if (previous !== undefined && !compacted) {
        const appendOnly = previous.every(
          (message, index) => JSON.stringify(message) === JSON.stringify(out[index]),
        );
        if (!appendOnly) {
          assert.equal(count, 2, `non-drop prefix change at turn ${turn}`);
          drops += 1;
        }
      }
      previous = structuredClone(out);

      const batch = turn === 20 || turn === 42 ? 2 : 1;
      const toolCalls = [];
      for (let k = 0; k < batch; k += 1) {
        toolCalls.push({ type: "toolCall", id: `t${turn}_${k}`, name: "act", arguments: {} });
      }
      canonical.push({ role: "assistant", content: toolCalls });
      for (let k = 0; k < batch; k += 1) {
        const id = `t${turn}_${k}`;
        const rawContent =
          turn % 5 === 0 && k === 0
            ? [{ type: "text", text: `text-only ${turn}` }]
            : turn % 3 === 0
              ? [{ type: "text", text: `one-img ${turn}` }, image]
              : [{ type: "text", text: `two-img ${turn}` }, image, img2];
        const replacement = handlers.get("tool_result")(
          { toolName: "act", toolCallId: id, content: rawContent, details: {}, isError: false },
          ctx,
        );
        canonical.push({
          role: "toolResult",
          toolCallId: id,
          toolName: "act",
          content: replacement ? replacement.content : rawContent,
          details: replacement ? replacement.details : {},
          isError: false,
        });
      }
    }
    assert.ok(drops >= 4, `expected repeated drops over 55 turns, got ${drops}`);
    await handlers.get("session_shutdown")?.();
  } finally {
    await rm(cwd, { recursive: true, force: true });
  }
}

console.log("image window contract ok");
