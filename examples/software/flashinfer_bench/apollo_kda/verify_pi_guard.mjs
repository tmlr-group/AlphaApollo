/** CPU-only contract witness against an operator-supplied Pi 1.5 installation. */
import assert from 'node:assert/strict';
import { mkdtempSync, readFileSync, writeFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { pathToFileURL, fileURLToPath } from 'node:url';

const sdk = resolve(process.argv[2]);
assert.equal(JSON.parse(readFileSync(join(sdk, 'package.json'))).version, '1.5.0');
const { loadExtensions } = await import(pathToFileURL(join(sdk,'dist/core/extensions/loader.js')));
const { ExtensionRunner } = await import(pathToFileURL(join(sdk,'dist/core/extensions/runner.js')));
const cwd = mkdtempSync(join(tmpdir(), 'fi-pi-guard-'));
try {
  writeFileSync(join(cwd,'main.py'),'x=1');
  const loaded = await loadExtensions([fileURLToPath(new URL('./repeat_guard.mjs', import.meta.url))], cwd);
  assert.deepEqual(loaded.errors, []);
  assert.equal(loaded.extensions.length, 1);
  const runner = new ExtensionRunner(loaded.extensions, loaded.runtime, cwd, {}, {});
  const event = {type:'tool_call',toolName:'read',toolCallId:'read',input:{path:'main.py'}};
  for (let i=0;i<3;i++) {
    assert.equal(await runner.emitToolCall(event),undefined);
    await runner.emitToolResult({type:'tool_result',toolName:'read',toolCallId:'read',input:event.input,content:[{type:'text',text:'x=1'}],isError:false});
  }
  assert.equal((await runner.emitToolCall(event)).block,true);
  assert.equal((await runner.emitToolCall(event)).terminate,false);
  assert.equal((await runner.emitToolCall(event)).terminate,true);
  writeFileSync(join(cwd,'main.py'),'x=2');
  assert.equal(await runner.emitToolCall(event),undefined);
  console.log('PI_1_5_GUARD_CONTRACT_PASS');
} finally { rmSync(cwd,{recursive:true}); }
