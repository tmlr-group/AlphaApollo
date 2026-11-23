const TOOL_LIST = 'workflow.experiment.tools';
const RETRIEVAL_TOOL = 'bio_database_retrieve';
const ROUND_PATH = 'workflow.experiment.task.rounds';
const CALLS_PATH = 'workflow.inference_budget.max_state_calls';
const SEEDS_PATH = 'workflow.inference_budget.seed_schedule';

const mirroredSettings = [
  [ROUND_PATH, CALLS_PATH],
  [GRADING_BUDGET, PROPOSAL_BUDGET],
];

const dependencies = [
  ...Object.keys(catalog.ranking.splits).map((split) => ({
    paths: [`workflow.splits.${split}.mapper.path`, `workflow.splits.${split}.mapper.sha256`,
      `workflow.splits.${split}.database_weight`, 'workflow.training_manifest.path', 'workflow.training_manifest.sha256'],
    note: 'The mapper must match the split and TRAIN manifest. A positive database weight also requires the database readout.',
  })),
  {paths:['workflow.runtime.audit', 'workflow.output_directory', 'workflow.evaluation.diana_results_dir'],
    note:'Auditing attaches Pi traces to the per-task Apollo scores.'},
  {paths:[ROUND_PATH, CALLS_PATH, SEEDS_PATH], note:'STATE rounds include the scout. Each call needs a distinct seed.'},
  {paths:['workflow.inputs.cells_per_perturbation', 'workflow.inference_budget.max_cells_per_candidate',
    'workflow.inference_budget.total_candidate_cells'], note:'Cells per candidate determine the cost. Reserve enough budget to scout all frozen candidates.'},
  {paths:[GRADING_BUDGET, 'workflow.experiment.task.proposal_top_k'],
    note:'An explicit top-k overrides the value derived from the budget fraction.'},
  {paths:['gateway.config.models.0.contextWindow', 'gateway.config.models.0.maxTokens', 'pi.compaction.enabled',
    'pi.compaction.reserveTokens', 'pi.compaction.keepRecentTokens'],
    note:'The context window bounds generation and affects when Pi compacts history.'},
  {paths:['gateway.id', 'gateway.config.models.0.id', 'gateway.config.baseUrl'],
    note:'The workflow uses the provider and model ID configured for the gateway.'},
  {paths:[TOOL_LIST, 'enabled.analysis', 'workflow.analysis.image', 'enabled.research_protocol',
    'workflow.research_protocol.max_tool_calls_per_inference', 'enabled.retrieval'],
    note:'Tool grants determine required bindings. Research recording uses the per-round tool budget.'},
  {paths:['enabled.retrieval', 'workflow.retrieval.mode', 'workflow.retrieval.cache_dir', 'workflow.retrieval.cache_ttl_s'],
    note:'Replay uses saved cache entries. Cache expiry applies in live mode.'},
  {paths:['workflow.runtime.audit.enabled', 'workflow.runtime.audit.directory',
    'workflow.runtime.audit.diana_results_dir', 'workflow.output.directory'],
    note:'Audit files go to the run directory by default. Use the results directory read by Diana Research for exports.'},
  {paths:['workflow.runtime.agent', 'workflow.runtime.session.timeout_s', 'workflow.timeout_s',
    'pi.retry.provider.timeoutMs', 'pi.httpIdleTimeoutMs'],
    note:'The session timeout covers the Pi process. HTTP and provider timeouts apply to requests inside it.'},
  {paths:['workflow.tools', 'workflow.tool_factory', 'workflow.tool_config'],
    note:'Agent-only tools require both the factory and its binding file.'},
];

function relatedSettings(profile, draft, path, synchronized) {
  const fields = allFields(profile, draft);
  return dependencies.filter(({paths}) => paths.includes(path)).map(({paths, note}) => ({
    note,
    fields: paths.filter((key) => key !== path && !synchronized.includes(key) &&
      fieldIsActive(draft, key) && fields.some((field) => field.path === key && !field.locked)),
  })).filter((group) => group.fields.length > 0);
}

function applyEdit(profile, draft, path, value) {
  write(draft, path, value);
  const linked = [];
  const set = (key, next) => {
    if (JSON.stringify(read(draft, key)) !== JSON.stringify(next)) {
      write(draft, key, next);
      linked.push(key);
    }
  };
  if (path === 'gateway.id' || path === 'gateway.config.models.0.id') {
    const {id, config} = draft.gateway;
    const modelPath = {gene:'workflow.experiment.model.name', agent:'workflow.model', ranking:'workflow.runtime.model'}[profile];
    set(modelPath, `${id}/${config.models[0].id}`);
  }
  if (profile !== 'gene') return linked;

  const tools = read(draft, TOOL_LIST);
  for (const [first, second] of mirroredSettings) {
    if (path === first) set(second, value);
    if (path === second) set(first, value);
  }
  if (path === 'enabled.retrieval') {
    if (!value) set(TOOL_LIST, tools.filter((tool) => tool !== RETRIEVAL_TOOL));
    else if (!tools.includes(RETRIEVAL_TOOL)) set(TOOL_LIST, [...tools, RETRIEVAL_TOOL]);
  } else if (path === 'enabled.analysis' && !value) {
    set(TOOL_LIST, tools.filter((tool) => !catalog.analysisTools.includes(tool)));
  } else if (path === 'enabled.research_protocol' && !value) {
    set(TOOL_LIST, tools.filter((tool) => !catalog.researchTools.includes(tool)));
  } else if (path === TOOL_LIST) {
    set('enabled.retrieval', tools.includes(RETRIEVAL_TOOL));
    set('enabled.analysis', tools.some((tool) => catalog.analysisTools.includes(tool)));
    if (tools.some((tool) => catalog.researchTools.includes(tool))) {
      set('enabled.research_protocol', true);
    }
  }
  return linked;
}

function suggestedEdits(profile, draft, issues) {
  if (profile !== 'gene') return [];
  const paths = new Set(issues.map(({path}) => path));
  const suggestions = [];
  const count = read(draft, CALLS_PATH);
  if (paths.has(SEEDS_PATH) && Number.isSafeInteger(count) && count > 0 && count <= 1000) {
    const original = read(draft, SEEDS_PATH);
    const seeds = new Set(original.filter((seed) => Number.isSafeInteger(seed) && seed >= 0));
    let next = original.reduce((high, seed) => seeds.has(seed) ? Math.max(high, seed) : high, -1) + 1;
    // A valid existing seed can be MAX_SAFE_INTEGER. Fill from zero if needed.
    if (!Number.isSafeInteger(next + count)) next = 0;
    while (seeds.size < count) seeds.add(next++);
    suggestions.push({path: SEEDS_PATH, value: [...seeds].slice(0, count),
      title: 'Repair seed schedule', detail: 'Keep valid seeds in order and resize the schedule to match the STATE call limit.'});
  }
  const cells = draft.workflow.inputs.cells_per_perturbation;
  if (paths.has('workflow.inference_budget.max_cells_per_candidate') && Number.isSafeInteger(cells)
      && cells > draft.workflow.inference_budget.max_cells_per_candidate) {
    suggestions.push({path:'workflow.inference_budget.max_cells_per_candidate', value:cells,
      title:'Raise the per-candidate cap', detail:'Set the cap to the cells per candidate for one call. Check the total budget separately.'});
  }
  const tools = read(draft, TOOL_LIST);
  if (paths.has('enabled.analysis') && draft.enabled.analysis
      && catalog.analysisTools.includes('response_matrix_inspect')
      && !tools.some((tool) => catalog.analysisTools.includes(tool))) {
    suggestions.push({path: TOOL_LIST, value: [...tools, 'response_matrix_inspect'],
      title: 'Add matrix inspection', detail: 'Grant the read-only response_matrix_inspect tool. Add an analysis binding to run it.'});
  }
  return suggestions;
}

const genePresets = {
  replay: {title:'Cache only', detail:'Enable replay retrieval with the SQLite cache on the target host.',
    edits:[['enabled.retrieval', true], ['workflow.retrieval.mode', 'replay']]},
  live: {title:'Live retrieval', detail:'Enable live retrieval. Cache refreshes use each provider rate limit.',
    edits:[['enabled.retrieval', true], ['workflow.retrieval.mode', 'live']]},
  protocol: {title:'Enable research records', detail:'Enable the research protocol and use the configured tool limit per round.',
    edits:[['enabled.research_protocol', true]]},
};

function orderedValue(value) {
  if (Array.isArray(value)) return value.map(orderedValue);
  if (objectValue(value)) {
    return Object.fromEntries(Object.keys(value).sort().map((key) => [key, orderedValue(value[key])]));
  }
  return value;
}

function changedSettings(profile, draft, baseline) {
  const changes = [];
  for (const {path} of allFields(profile, draft)) {
    if (!fieldIsActive(draft, path)) continue;
    const before = read(baseline, path);
    const after = read(draft, path);
    if (JSON.stringify(orderedValue(before)) !== JSON.stringify(orderedValue(after))) {
      changes.push({path, before, after});
    }
  }
  return changes;
}
