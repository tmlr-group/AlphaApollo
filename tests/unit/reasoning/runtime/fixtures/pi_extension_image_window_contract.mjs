import assert from "node:assert/strict";
import { ImageWindow } from "../../../../../alphaapollo/reasoning/agents/external/bridge/pi_extension.ts";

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

// The conversation after n tool calls, as Pi passes it to the context hook (every
// image restored; the window decides which keep them).
function conversation(n) {
  const messages = [{ role: "user", content: [{ type: "text", text: "task" }] }, initial];
  for (let i = 1; i <= n; i += 1) messages.push(call(`c${i}`), result(`c${i}`));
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
  assert.equal(window.capacity, 5);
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

// Messages that disappear (compaction) leave the window; the rest keep their places.
{
  const window = new ImageWindow(2, 2);
  window.apply(conversation(3));
  const compacted = [{ role: "user", content: [{ type: "text", text: "summary" }] }, call("c3"), result("c3"), call("c4"), result("c4")];
  const out = window.apply(compacted);
  assert.deepEqual(imagesOf(out), [2, 4]);
}

console.log("image window contract ok");
