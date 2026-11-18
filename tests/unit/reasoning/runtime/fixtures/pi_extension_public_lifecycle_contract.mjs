import assert from "node:assert/strict";
import initialize, { PublicLifecycleContinuation } from "../../../../../alphaapollo/reasoning/agents/external/bridge/pi_extension.ts";
const receipt = {environment_terminated:false,next_action_required:true,episode_steps_used:820,max_episode_steps:1050,remaining_steps:230};
const make = (r=receipt,d=6000) => new PublicLifecycleContinuation(JSON.stringify({deadline_unix_s:d,receipt:r}));
assert.equal(new PublicLifecycleContinuation().feedback("stop",0),undefined);
for (const reason of ["error","aborted","length",undefined]) assert.equal(make().feedback(reason,0),undefined);
for (const r of [{...receipt,environment_terminated:true},{...receipt,remaining_steps:0},{...receipt,next_action_required:false},{...receipt,remaining_steps:231},{...receipt,remaining_calls:0}]) assert.equal(make(r).feedback("stop",0),undefined);
assert.equal(make().feedback("stop",6000),undefined);
const once=make();const text=once.feedback("stop",846);assert.match(text,/"remaining_steps":230/);assert.match(text,/"remaining_time_s":5154/);
assert.equal(once.feedback("stop",847),undefined);
assert.doesNotMatch(text,/native_success|score|ground_truth|deadline_unix_s/);
const error=make();error.observe([{type:"text",text:JSON.stringify({...receipt,tool:{ok:false}})}]);assert.ok(error.feedback("stop",10));
const done=make();done.observe([{type:"text",text:JSON.stringify({...receipt,environment_terminated:true})}]);assert.equal(done.feedback("stop",10),undefined);
const stale=make();stale.observe([{type:"text",text:"ordinary text"}]);assert.equal(stale.feedback("stop",10),undefined);
const {remaining_steps, ...counters} = receipt;
const wrapped=make();wrapped.observe([{type:"text",text:JSON.stringify({content:JSON.stringify(counters)})}]);assert.match(wrapped.feedback("stop",10),/"remaining_steps":230/);
const wrappedDone=make();wrappedDone.observe([{type:"text",text:JSON.stringify({content:JSON.stringify({...counters,environment_terminated:true})})}]);assert.equal(wrappedDone.feedback("stop",10),undefined);
const derived=make(counters);assert.match(derived.feedback("stop",10),/"remaining_steps":230/);
console.log("public lifecycle contract PASS");

// Preserve main's lifecycle continuation, but never let it exceed an opted-in
// native generation budget. Unconfigured sessions retain the original behavior.
for (const budget of [undefined, 1, 2]) {
  const hooks = new Map();
  const followUps = [];
  process.env.ALPHAAPOLLO_PI_PUBLIC_LIFECYCLE = JSON.stringify({deadline_unix_s: Date.now()/1000 + 600, receipt});
  if (budget === undefined) delete process.env.ALPHAAPOLLO_PI_MAX_TURNS;
  else process.env.ALPHAAPOLLO_PI_MAX_TURNS = String(budget);
  await initialize({
    on(name, handler) { const handlers=hooks.get(name) ?? []; handlers.push(handler); hooks.set(name,handlers); },
    sendUserMessage(...args) { followUps.push(args); },
  });
  const context = {abort() { throw new Error("natural stop should not be aborted"); }, sessionManager: {getSessionId() {return "fixture";}}};
  for (const h of hooks.get("turn_end") ?? []) h({message: {stopReason: "stop"}}, context);
  for (const h of hooks.get("agent_end") ?? []) h({messages: [{role: "assistant", stopReason: "stop"}]}, context);
  assert.equal(followUps.length, budget === 1 ? 0 : 1);
}
delete process.env.ALPHAAPOLLO_PI_PUBLIC_LIFECYCLE;
delete process.env.ALPHAAPOLLO_PI_MAX_TURNS;
console.log("public lifecycle/native turn budget interaction PASS");
