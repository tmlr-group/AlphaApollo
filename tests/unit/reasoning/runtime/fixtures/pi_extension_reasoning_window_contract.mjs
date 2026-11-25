import assert from "node:assert/strict";
import {windowReasoningHistory} from "../../../../../alphaapollo/reasoning/agents/external/bridge/pi_extension.ts";

const turn = (index) => ({
  role: "assistant",
  content: [
    {type: "thinking", thinking: `reasoning ${index}`},
    {type: "text", text: `answer ${index}`},
    {type: "toolCall", id: `c${index}`, name: "vla_act", arguments: {}},
  ],
});
const result = (index) => ({role: "toolResult", toolCallId: `c${index}`, content: [{type: "text", text: "ok"}]});
const messages = [{role: "user", content: "task"}, turn(1), result(1), turn(2), result(2), turn(3), result(3)];
const original = JSON.stringify(messages);

const windowed = windowReasoningHistory(messages, 1);
assert.equal(JSON.stringify(messages), original);  // the session record is never edited
assert.equal(windowed.length, messages.length);
assert.deepEqual(windowed[1].content.map((block) => block.type), ["text", "toolCall"]);
assert.deepEqual(windowed[3].content.map((block) => block.type), ["text", "toolCall"]);
assert.deepEqual(windowed[5], messages[5]);  // the latest reasoning is kept
assert.deepEqual(windowed[2], messages[2]);
assert.deepEqual(windowReasoningHistory(messages, 0)[5].content.map((block) => block.type), ["text", "toolCall"]);
assert.deepEqual(windowReasoningHistory(messages, 5), messages);
