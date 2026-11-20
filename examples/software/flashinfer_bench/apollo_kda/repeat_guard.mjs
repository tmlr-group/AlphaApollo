/** Opt-in FlashInfer guard. Uses Pi 1.5 tool hooks, never shared runtime patches. */
import { createHash } from 'node:crypto';
import { readFileSync, readdirSync, lstatSync } from 'node:fs';
import { resolve } from 'node:path';

const digest = (value) => createHash('sha256').update(value).digest('hex');
function stable(value) {
  if (Array.isArray(value)) return value.map(stable);
  if (value && typeof value === 'object') {
    return Object.fromEntries(Object.keys(value).sort().map(k => [k, stable(value[k])]));
  }
  return value;
}
function fingerprint(cwd, input) {
  // Changes to the candidate or local harnesses invalidate old observations.
  // Oversized/unknown trees disable the guard rather than assume equivalence.
  try {
    const paths = readdirSync(cwd).filter(n => n.endsWith('.py')).sort().map(n => resolve(cwd, n));
    if (typeof input.path === 'string') paths.push(resolve(cwd, input.path));
    if (typeof input.command === 'string') {
      for (const token of input.command.split(/[;\s]+/)) {
        if (token.endsWith('.py')) paths.push(resolve(cwd, token));
      }
    }
    let bytes = 0;
    const parts = [];
    for (const path of [...new Set(paths)]) {
      let stat;
      try { stat = lstatSync(path); } catch { parts.push([path, 'absent']); continue; }
      if (!stat.isFile()) return null;
      bytes += stat.size;
      if (bytes > 5 * 1024 * 1024) return null;
      parts.push([path, digest(readFileSync(path))]);
    }
    return digest(JSON.stringify(parts));
  } catch { return null; }
}

export default function repeatGuard(pi) {
  const observations = new Map();
  const pending = new Map();
  const monitored = new Set(['read', 'ncu_report', 'ncu_profile']);
  pi.on('session_start', () => { observations.clear(); pending.clear(); });
  pi.on('tool_call', (event, context) => {
    // Arbitrary bash can have external side effects; never suppress it solely
    // because its stdout repeats. Package/profile caching handles expensive NCU.
    const command = event.input.command;
    const readonlyInspection = event.toolName === 'bash' && typeof command === 'string'
      && !/[|&<>$`"'\\\n]/.test(command)
      && command.split(';').every(part => /^(head|tail|cat|wc|echo)(\s|$)/.test(part.trim()))
      && command.split(/[;\s]+/).some(token => token.endsWith('.py'));
    if (!monitored.has(event.toolName) && !readonlyInspection) return;
    const files = fingerprint(context.cwd, event.input);
    if (files === null) return;
    const key = digest(JSON.stringify([event.toolName, stable(event.input), files]));
    const previous = observations.get(key);
    if (previous && previous.count >= 3) {
      previous.blocked += 1;
      return {
        block: true,
        terminate: previous.blocked >= 3,
        reason: 'FlashInfer repeated-call guard: three identical results with unchanged code. ' +
          'Change the candidate/harness, read a different report offset, or submit the current candidate. ' +
          (previous.blocked >= 3 ? 'Repeated warnings ignored; stopping this tool batch. No extra turns or score are granted.' : 'No tool was executed.'),
      };
    }
    pending.set(event.toolCallId, key);
  });
  pi.on('tool_result', event => {
    const key = pending.get(event.toolCallId);
    pending.delete(event.toolCallId);
    if (!key) return;
    // Profile IDs change per execution. The Python profiler caches identical
    // requests; ignore only its explicit cache-hit marker when comparing results.
    const content = event.content.map(block => {
      if (block.type !== 'text') return block;
      try {
        const data = JSON.parse(block.text);
        delete data.reused;
        return { ...block, text: JSON.stringify(stable(data)) };
      } catch { return block; }
    });
    const result = digest(JSON.stringify([content, Boolean(event.isError)]));
    const prev = observations.get(key);
    observations.set(key, { result, count: prev?.result === result ? prev.count + 1 : 1, blocked: 0 });
  });
}
