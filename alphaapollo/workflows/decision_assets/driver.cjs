'use strict';
const fs = require('node:fs');
const {inspect} = require('./bridge.cjs');
const core = require('./graph-core.cjs');
try {
  const {manifest, task, log, response} = JSON.parse(fs.readFileSync(0, 'utf8'));
  const engine = inspect(manifest, task);
  if (response !== undefined) {
    process.stdout.write(JSON.stringify({log: engine.accept(log, response)}));
  } else {
    const state = engine.advance(log);
    process.stdout.write(JSON.stringify(state.config
      ? {config: state.config, yaml: core.dump(state.config), trace: state.trace}
      : {request: state.request}));
  }
} catch (error) {
  process.stderr.write(error.message + '\n');
  process.exitCode = 1;
}
