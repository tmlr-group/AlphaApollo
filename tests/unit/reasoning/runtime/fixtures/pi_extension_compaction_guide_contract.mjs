import assert from "node:assert/strict";
import {mkdtempSync, rmSync, writeFileSync} from "node:fs";
import {tmpdir} from "node:os";
import {join} from "node:path";
import {
  endpointCompactionGuide,
  robotCompactionInputs,
} from "../../../../../alphaapollo/reasoning/agents/external/bridge/pi_extension.ts";

const task = {role: "user", content: [{type: "text", text: "Put the cup in the basket."}]};
const call = {role: "assistant", content: [{type: "toolCall", id: "c1", name: "vla_act", arguments: {}}]};
const result = {role: "toolResult", toolCallId: "c1", content: [{type: "text", text: "moved"}]};
const split = {
  firstKeptEntryId: "e9", tokensBefore: 120000, fileOps: {}, settings: {},
  messagesToSummarize: [task], turnPrefixMessages: [call, result], isSplitTurn: true,
};

// Without a guide, Pi's preparation and instructions are passed through unchanged.
let inputs = robotCompactionInputs(split, undefined, undefined);
assert.equal(inputs.preparation, split);
assert.equal(inputs.customInstructions, undefined);
assert.equal(inputs.merged, false);

// With a guide, the task message and the split-turn prefix are summarized together.
inputs = robotCompactionInputs(split, undefined, "Robot focus.");
assert.deepEqual(inputs.preparation.messagesToSummarize, [task, call, result]);
assert.deepEqual(inputs.preparation.turnPrefixMessages, []);
assert.equal(inputs.preparation.isSplitTurn, false);
assert.equal(inputs.preparation.firstKeptEntryId, "e9");
assert.equal(inputs.customInstructions, "Robot focus.");
assert.equal(inputs.merged, true);
assert.equal(split.isSplitTurn, true);  // The original preparation is not modified.

// A manual /compact focus is kept after the guide; an unsplit history stays as it is.
const whole = {...split, messagesToSummarize: [task, call, result], turnPrefixMessages: [], isSplitTurn: false};
inputs = robotCompactionInputs(whole, "Keep the basket ids.", "Robot focus.");
assert.equal(inputs.preparation, whole);
assert.equal(inputs.customInstructions, "Robot focus.\n\nKeep the basket ids.");
assert.equal(inputs.merged, false);

// The guide comes from the Environment's endpoint file, when it advertises one.
const directory = mkdtempSync(join(tmpdir(), "pi-guide-"));
try {
  assert.equal(endpointCompactionGuide(directory), undefined);
  const endpoint = {host: "127.0.0.1", port: 1, token: "t", compaction_summary: true};
  writeFileSync(join(directory, ".alphaapollo-environment.json"), JSON.stringify(endpoint));
  assert.equal(endpointCompactionGuide(directory), undefined);
  for (const guide of ["", "  ", 7]) {
    writeFileSync(join(directory, ".alphaapollo-environment.json"), JSON.stringify({...endpoint, compaction_guide: guide}));
    assert.equal(endpointCompactionGuide(directory), undefined);
  }
  writeFileSync(join(directory, ".alphaapollo-environment.json"), JSON.stringify({...endpoint, compaction_guide: "Robot focus."}));
  assert.equal(endpointCompactionGuide(directory), "Robot focus.");
  writeFileSync(join(directory, ".alphaapollo-environment.json"), "{not json");
  assert.equal(endpointCompactionGuide(directory), undefined);
} finally {
  rmSync(directory, {recursive: true, force: true});
}
