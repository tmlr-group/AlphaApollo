import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, writeFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import guard from './repeat_guard.mjs';

test('unchanged reads blocked, warnings terminate, code edits and pages reset', () => {
  const cwd = mkdtempSync(join(tmpdir(), 'fi-guard-'));
  try {
    writeFileSync(join(cwd, 'main.py'), 'x=1');
    const hooks = {};
    guard({ on: (name, fn) => { hooks[name] = fn; } });
    const call = { toolName: 'read', toolCallId: 'a', input: {path: 'main.py'} };
    for (let i=0;i<3;i++) {
      assert.equal(hooks.tool_call(call, {cwd}), undefined);
      hooks.tool_result({toolCallId:'a', content:[{type:'text',text:'x=1'}]});
    }
    assert.equal(hooks.tool_call(call, {cwd}).block, true);
    assert.equal(hooks.tool_call(call, {cwd}).terminate, false);
    assert.equal(hooks.tool_call(call, {cwd}).terminate, true);
    writeFileSync(join(cwd, 'main.py'), 'x=2');
    assert.equal(hooks.tool_call(call, {cwd}), undefined);
    assert.equal(hooks.tool_call({...call,toolName:'bash'}, {cwd}), undefined);
    for (let offset=0;offset<6;offset++) {
      const page={toolName:'ncu_report',toolCallId:'page',input:{run_id:'x',offset}};
      assert.equal(hooks.tool_call(page,{cwd}),undefined);
      hooks.tool_result({toolCallId:'page',content:[{type:'text',text:'same text on different pages'}]});
    }
    hooks.session_start();
    assert.equal(hooks.tool_call(call,{cwd}),undefined);
  } finally {rmSync(cwd,{recursive:true});}
});

test('read-only harness inspection loop is guarded, changed external file is allowed', () => {
  const cwd = mkdtempSync(join(tmpdir(), 'fi-shell-'));
  const outside = mkdtempSync(join(tmpdir(), 'fi-harness-'));
  try {
    const path = join(outside,'harness.py');
    writeFileSync(path,'x=1');
    const hooks={};
    guard({on:(name,fn)=>{hooks[name]=fn;}});
    const event={toolName:'bash',toolCallId:'b',input:{command:`head -c 300 ${path}; echo; tail -c 300 ${path}`}};
    for(let i=0;i<3;i++) {
      assert.equal(hooks.tool_call(event,{cwd}),undefined);
      hooks.tool_result({toolCallId:'b',content:[{type:'text',text:'x=1'}]});
    }
    assert.equal(hooks.tool_call(event,{cwd}).block,true);
    writeFileSync(path,'x=2');
    assert.equal(hooks.tool_call(event,{cwd}),undefined);
    assert.equal(hooks.tool_call({...event,input:{command:'python train.py'}},{cwd}),undefined);
  } finally {rmSync(cwd,{recursive:true});rmSync(outside,{recursive:true});}
});
