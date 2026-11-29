const catalog = JSON.parse(document.getElementById('editor-data').textContent);
const clone = (value) => structuredClone(value);
const GRADING = 'workflow.experiment.grading';
const GRADING_OPTIONS = `${GRADING}.options`;
const GRADING_BUDGET = `${GRADING_OPTIONS}.metrics.budget_fraction`;
const PROPOSAL_BUDGET = 'workflow.experiment.task.proposal_budget_fraction';
const read = (object, path) => path.split('.').reduce((value, key) => value[key], object);
const write = (object, path, value) => {
  const keys = path.split('.');
  const last = keys.pop();
  keys.reduce((target, key) => target[key], object)[last] = value;
};
const own = (object, key) => Object.hasOwn(object, key);
const objectValue = (value) => value !== null && typeof value === 'object' && !Array.isArray(value);
const ordinal = (key) => /^[A-Za-z_][\w-]*$/.test(key) && !/^(?:y|yes|n|no|on|off|true|false|null)$/i.test(key)
  ? key : JSON.stringify(key);
function fresh(profile) {
  const workflow = clone(catalog[profile]);
  const enabled = {};
  const included = {};
  if (profile === 'gene') {
    workflow.experiment.grading = clone(catalog.grading);
    for (const [key, fallback] of Object.entries(catalog.optional)) {
      enabled[key] = workflow[key] !== null;
      if (workflow[key] === null) workflow[key] = clone(fallback);
    }
    for (const name of Object.keys(workflow.retrieval.sources)) included[name] = true;
  }
  const {settings: pi, gateway} = clone(catalog.piProfiles[profile]);
  return {workflow, enabled, included, pi, gateway};
}

function yamlMap(value, indent = '') {
  return Object.entries(value).map(([key, item]) => {
    const name = `${indent}${ordinal(key)}:`;
    return objectValue(item) && Object.keys(item).length
      ? `${name}\n${yamlMap(item, indent + '  ')}` : `${name} ${JSON.stringify(item)}`;
  }).join('\n');
}

function makeFiles(profile, draft) {
  const workflow = clone(draft.workflow);
  let name = 'agent-only.yaml';
  if (profile === 'ranking') name = 'frozen-ranking.yaml';
  if (profile === 'gene') {
    name = 'gene-discovery.yaml';
    for (const [key, enabled] of Object.entries(draft.enabled)) {
      if (!enabled) workflow[key] = null;
    }
    if (workflow.retrieval) {
      workflow.retrieval.sources = Object.fromEntries(Object.entries(workflow.retrieval.sources)
        .filter(([source]) => draft.included[source]));
    }
  }
  if (profile === 'gene') {
    if (!workflow.runtime.audit.enabled) delete workflow.runtime.audit;
    if (JSON.stringify(orderedValue(workflow.experiment.grading)) === JSON.stringify(orderedValue(catalog.grading))) {
      workflow.experiment.grading = catalog.grading.type;
    }
  }
  const yaml = yamlMap(profile === 'gene' ? { defaults: ['_self_'], ...workflow } : workflow) + '\n';
  const pi = clone(draft.pi);
  for (const key of ['timeoutMs', 'maxRetries']) {
    if (pi.retry.provider[key] === null) delete pi.retry.provider[key];
  }
  const json = (value) => JSON.stringify(value, null, 2) + '\n';
  return {
    [name]: yaml,
    'settings.json': json(pi),
    'models.json': json({providers: {[draft.gateway.id]: draft.gateway.config}}),
  };
}

const fieldMeta = {
  'workflow.workflow': {locked:true},
  'workflow.dataset': {locked:true},
  'workflow.evo2_enabled': {locked:true, hint:'Evo2 is disabled in this workflow.'},
  'workflow.runtime.pi_version': {locked:true},
  'workflow.runtime.reasoning_effort': {choices:catalog.reasoningEfforts, hint:'Pi thinking level. The provider determines how it applies each level.'},
  'workflow.runtime.served_checkpoint_revision': {nullable:true, hint:'Record the checkpoint revision supplied by the gateway operator when available.'},
  'workflow.runtime.model': {locked:true, hint:'Synced with the Pi provider and model ID in Gateway.'},
  'workflow.runtime.concurrency': {min:1, max:128, integer:true},
  'workflow.runtime.timeout_s': {min:0, exclusive:true},
  'workflow.runtime.max_tool_attempts': {min:3, max:32, integer:true},
  'workflow.evaluation.effects': {type:'object', nullable:true, hint:'Set this artifact for grading after prediction. Leave it blank for prediction only.'},
  'workflow.evaluation.parquet_member': {nullable:true, hint:'Enter the member path for a ZIP input. Leave it blank for a Parquet input.'},
  'workflow.evaluation.diana_results_dir': {nullable:true},
  'workflow.evaluation.hit_fraction': {min:0, exclusive:true, max:1},
  'workflow.evaluation.budget_fraction': {min:0, exclusive:true, max:1},
  'workflow.evaluation.fdr_target': {min:0, max:1},
  'workflow.evaluation.tie_permutations': {min:1, integer:true},
  'workflow.evaluation.tie_seed': {min:0, integer:true},
  'workflow.version': { locked: true, hint: 'Schema version supported by this launcher.' },
  'workflow.experiment.task.type': { locked: true },
  [`${GRADING}.type`]: {locked:true, hint:'Gene Discovery uses the Diana PerturbHD protocol.'},
  [GRADING_BUDGET]: {min:0, exclusive:true, max:1, hint:'The proposal budget uses this fraction. The default top-k rounds up the candidate count times this fraction.'},
  [`${GRADING_OPTIONS}.metrics.fdr_target`]: {min:0, max:1, hint:'Fraction used as the FDR threshold in final scoring.'},
  [`${GRADING_OPTIONS}.validation.max_calls`]: {min:1, integer:true, hint:'Maximum evaluation calls. Adaptive Gene Discovery runs one final batch evaluation.'},
  [`${GRADING_OPTIONS}.sandbox.entrypoint`]: {locked:true, hint:'Defined by the protected evaluator image.'},
  [`${GRADING_OPTIONS}.sandbox.timeout_seconds`]: {min:0, exclusive:true, hint:'Timeout in seconds for each evaluation.'},
  [`${GRADING_OPTIONS}.sandbox.max_input_bytes`]: {min:1, integer:true, hint:'Maximum JSON input in bytes.'},
  [`${GRADING_OPTIONS}.sandbox.max_output_bytes`]: {min:1, integer:true, hint:'Maximum evaluator output in bytes.'},
  [`${GRADING_OPTIONS}.sandbox.memory`]: {hint:'Container memory limit, for example 512m or 1g.'},
  [`${GRADING_OPTIONS}.sandbox.pids_limit`]: {min:1, integer:true, hint:'Maximum process count inside the evaluator container.'},
  [PROPOSAL_BUDGET]: {locked:true, hint:'Synced with the Diana evaluation budget fraction.'},
  'workflow.experiment.task.proposal_top_k': {type: 'number', nullable: true, min: 1, integer: true, hint: 'Leave blank to derive top-k from the scoring budget.'},
  'workflow.runtime.agent': { locked: true, hint: 'Native Pi reads its gateway provider from models.json.' },
  'workflow.agent': { locked: true, hint: 'Native Pi reads its gateway provider from models.json.' },
  'workflow.experiment.model.name': { locked: true, hint: 'Edit the provider and model ID in Gateway.' },
  'workflow.model': { locked: true, hint: 'Edit the provider and model ID in Gateway.' },
  'workflow.runtime.audit.enabled': {hint: 'Save requests, tool responses, and compaction events for each Pi session.'},
  'workflow.runtime.audit.directory': {nullable: true, hint: 'Defaults to pi-audit in the run directory. Custom directories require current-user ownership and mode 0700.'},
  'workflow.runtime.audit.diana_results_dir': {nullable: true, hint: 'Set the Diana results directory to export audit evidence. Leave it blank for local audit files.'},
  'workflow.runtime.session.timeout_s': { min: 0, exclusive: true, hint: 'Wall-clock limit for the entire Pi process, in seconds.' },
  'workflow.timeout_s': { min: 0, exclusive: true, hint: 'Wall-clock limit for the entire Pi process, in seconds.' },
  'workflow.inputs.dataset_id': { choices: [...new Set([catalog.gene.inputs.dataset_id, ...catalog.datasets])] },
  'workflow.inputs.gpu': { hint: 'Enter the device string or supply it through an environment variable.' },
  'workflow.memory.mode': { locked: true, hint: 'Adaptive Gene Discovery runs with memory disabled.' },
  'workflow.memory.profile': { choices: catalog.memoryProfiles, hint: 'Applies when memory is enabled.' },
  'workflow.memory.cross_run': { locked: true },
  'workflow.memory.backend': { locked: true },
  'workflow.memory.backend_config': { locked: true },
  'workflow.retrieval.mode': { choices: ['live', 'replay'], hint: 'Replay reads existing cache entries regardless of age.' },
  'workflow.retrieval.timeout_s': { min: 0, exclusive: true, max: 60, hint: 'Timeout in seconds for database HTTP requests.' },
  'workflow.retrieval.cache_ttl_s': { min: 0, exclusive: true, hint: 'Cache lifetime in seconds in live mode.' },
  'workflow.retrieval.max_retry_delay_s': { min: 0, exclusive: true, max: 60, hint: 'Stop retrying when the requested delay exceeds this many seconds.' },
  'workflow.retrieval.max_attempts': { min: 1, max: 5, integer: true },
  'workflow.research_protocol.name': { locked: true },
  'workflow.research_protocol.max_tool_calls_per_inference': { min: 3, max: 1000, integer: true },
  'workflow.target_scoring.method': { locked: true, hint: 'This launcher uses train_ridge for target scoring.' },
  'workflow.target_scoring.alphas': { hint: 'Array of positive Ridge penalties.' },
  'workflow.public_evidence': {type: 'object', hint: 'JSON object passed to AgentTask as public evidence.'},
  'workflow.tool_factory': { nullable: true, hint: 'Trusted module:factory reference. Required when tools are enabled.' },
  'workflow.tool_config': { nullable: true, hint: 'Binding file for the tool factory. Resolve the path from the YAML file.' },
  'workflow.analysis.pathway_profile.gene_sets': {type: 'object', hint: 'JSON object mapping gene-set names to arrays of gene IDs.'},
  'workflow.analysis.image': {hint: 'Specify a digest-pinned image when analysis is enabled.'},
  'pi.httpIdleTimeoutMs': { min: 0, integer: true, hint: 'HTTP stream idle timeout in milliseconds.' },
  'pi.retry.maxRetries': { min: 0, integer: true },
  'pi.retry.baseDelayMs': { min: 0, integer: true },
  'pi.retry.maxAgentDelayMs': { min: 0, integer: true },
  'pi.retry.provider.maxRetryDelayMs': { min: 0, integer: true },
  'pi.retry.provider.timeoutMs': { type: 'number', nullable: true, min: 0, integer: true, hint: 'Provider timeout in milliseconds. Leave blank for the provider default.' },
  'pi.retry.provider.maxRetries': { type: 'number', nullable: true, min: 0, integer: true, hint: 'Leave blank for the provider default.' },
  'pi.compaction.reserveTokens': { min: 1, integer: true, hint: 'Pi starts compaction near contextWindow minus this reserve.' },
  'pi.compaction.keepRecentTokens': { min: 1, integer: true, hint: 'Target token count for recent messages retained during compaction.' },
  'gateway.id': { hint: 'Provider name used in the workflow model reference.' },
  'gateway.config.baseUrl': { hint: 'Enter the deployment endpoint or set BIO_PI_BASE_URL on the launch host.' },
  'gateway.config.api': { locked: true, hint: 'OpenAI-compatible Chat Completions API.' },
  'gateway.config.apiKey': { hint: 'Use an environment variable reference such as $POOL_API_KEY.' },
  'gateway.config.headers': { type: 'object', hint: 'X-Conversation-ID identifies the Pi invocation.' },
  'gateway.config.models.0.id': { hint: 'Model ID returned by /v1/models on the target gateway.' },
  'gateway.config.models.0.contextWindow': { min: 1, integer: true, hint: 'Pi context window in tokens.' },
  'gateway.config.models.0.maxTokens': { min: 1, integer: true, hint: 'Maximum output tokens per generation.' },
  'gateway.config.models.0.samplingParams': { type: 'object', hint: 'vLLM sampling parameters such as temperature and top_p.' },
  'gateway.config.models.0.compat.thinkingFormat': { choices:['qwen-chat-template','qwen','chat-template','openai'] },
  'gateway.config.models.0.compat.maxTokensField': { choices:['max_tokens','max_completion_tokens'] },
};

function descriptor(path, value) {
  const meta = { ...fieldMeta[path] };
  if (path.endsWith('.database_weight')) Object.assign(meta, {min:0, max:1});
  if (path.includes('.prompts.')) meta.type = 'textarea';
  if (['workflow.experiment.tools', 'workflow.tools'].includes(path)) {
    meta.hint = (path === 'workflow.tools' ? catalog.agentTools : catalog.geneTools).join(' · ');
  }
  if (/\.sources\.\w+\./.test(path)) {
    const [, source, field] = path.match(/\.sources\.(\w+)\.(.+)/);
    if (field === 'requests_per_second') meta.hint = `Default limit of ${catalog.rateCeilings[source]} requests per second${source === 'pubmed' ? '. The limit is 10 with an API key environment variable.' : '.'}`;
    if (field === 'usage') meta.choices = ['', 'academic', 'licensed'];
    if (['usage', 'api_key_env', 'license_reference'].includes(field)) meta.nullable = true;
    if ((field === 'api_key_env' && source !== 'pubmed') ||
      (['usage', 'license_reference', 'license_accepted'].includes(field) && source !== 'kegg')) {
      meta.locked = true;
      meta.hint = 'The provider defines this setting.';
    }
  }
  if (value === null) meta.nullable ??= true;
  meta.type ??= Array.isArray(value) ? 'array' : typeof value === 'boolean' ? 'boolean'
    : typeof value === 'number' ? 'number' : 'text';
  return { path, ...meta };
}

function fieldIsActive(draft, path) {
  if (path.startsWith('workflow.runtime.audit.') && !path.endsWith('.enabled')
      && !draft.workflow.runtime?.audit?.enabled) return false;
  for (const [part, enabled] of Object.entries(draft.enabled)) {
    if (!enabled && path.startsWith(`workflow.${part}.`)) return false;
  }
  if (path.startsWith('included.') && !draft.enabled.retrieval) return false;
  const source = path.match(/^workflow\.retrieval\.sources\.(\w+)\./)?.[1];
  return !source || draft.included[source];
}

function validate(profile, draft, parseErrors) {
  const issues = [];
  const add = (path, text) => issues.push({path, text});
  const ready = (path) => fieldIsActive(draft, path);
  const {workflow: w, enabled, included} = draft;
  const activeFields = allFields(profile, draft);
  for (const [path, text] of parseErrors) {
    if (ready(path) && activeFields.some((field) => field.path === path)) add(path, text);
  }
  for (const field of activeFields.filter(({path, locked}) => !locked && ready(path))) {
    const value = read(draft, field.path);
    if (value === null && field.nullable) continue;
    if (field.path !== 'gateway.config.baseUrl' &&
        (field.type === 'text' || field.type === 'textarea') && (!value || !value.trim())) {
      add(field.path, 'Enter a non-empty value.');
    }
    if (field.type === 'number' && (!Number.isFinite(value) ||
      (field.integer && !Number.isSafeInteger(value)) ||
      (field.min !== undefined && (field.exclusive ? value <= field.min : value < field.min)) ||
      (field.max !== undefined && value > field.max))) add(field.path, 'The value is outside the allowed range.');
  }

  if (profile === 'ranking') {
    for (const {path} of activeFields) {
      if (ready(path) && path.endsWith('.sha256') && !/^[a-f0-9]{64}$/.test(read(draft, path))) {
        add(path, 'Enter the file digest as 64 hexadecimal characters.');
      }
    }
    const effects = w.evaluation.effects;
    if (effects !== null && (!objectValue(effects) || Object.keys(effects).length !== 2 ||
        typeof effects.path !== 'string' || !effects.path.trim() ||
        typeof effects.sha256 !== 'string' || !/^[a-f0-9]{64}$/.test(effects.sha256))) {
      add('workflow.evaluation.effects', 'Supply a path and a 64-digit hexadecimal file digest.');
    }
    validateGateway(draft, add);
    return issues;
  }
  const toolPath = profile === 'gene' ? 'workflow.experiment.tools' : 'workflow.tools';
  const tools = read(draft, toolPath);
  const toolOptions = profile === 'gene' ? catalog.geneTools : catalog.agentTools;
  if (new Set(tools).size !== tools.length || tools.some((id) => !toolOptions.includes(id))) {
    add(toolPath, 'Use distinct tool IDs supported by this launcher.');
  }
  if (profile === 'gene') validateGene(w, enabled, included, add);
  else {
    if (!w.candidates.length || new Set(w.candidates).size !== w.candidates.length ||
      w.candidates.some((id) => typeof id !== 'string' || !id.trim())) {
      add('workflow.candidates', 'Supply distinct, non-empty candidate IDs.');
    }
    if (tools.length ? !w.tool_factory || !w.tool_config : w.tool_factory !== null || w.tool_config !== null) {
      add('workflow.tool_factory', 'Set both the factory and binding file when tools are enabled. Leave both blank otherwise.');
    }
  }
  const prompts = profile === 'gene' ? w.experiment.prompts : w.prompts;
  const braces = [...prompts.user_template.matchAll(/\{\{|\}\}|\{([A-Za-z_]\w*):?\}|[{}]/g)];
  const variables = new Set(braces.map((match) => match[1]).filter(Boolean));
  const required = catalog.promptVariables;
  if (braces.some((match) => match[0].length === 1) ||
      variables.size !== required.length || required.some((name) => !variables.has(name))) {
    add(profile === 'gene' ? 'workflow.experiment.prompts.user_template' : 'workflow.prompts.user_template',
      `Use ${required.join(', ')} as plain placeholders. Double any literal braces.`);
  }
  validateGateway(draft, add);
  return [...new Map(issues.map((issue) => [`${issue.path}:${issue.text}`, issue])).values()];
}

function validateGateway(draft, add) {
  const {id, config} = draft.gateway;
  const model = config.models[0];
  if (!/^[A-Za-z0-9][A-Za-z0-9._-]*$/.test(id)) {
    add('gateway.id', 'Use letters, numbers, hyphens, dots, or underscores for the Pi provider name.');
  }
  if (config.baseUrl) {
    try {
      const url = new URL(config.baseUrl);
      const authority = config.baseUrl.match(/^https?:\/\/([^/]+)/i)?.[1];
      if (!authority || authority.includes('@') || /[\s?#\\]/.test(config.baseUrl) ||
          !url.hostname) {
        throw Error('Invalid base URL');
      }
    } catch {
      add('gateway.config.baseUrl', 'Enter an HTTP or HTTPS gateway URL without credentials, a query, or a fragment.');
    }
  }
  const envRef = /^\$[A-Za-z_][A-Za-z_0-9]*$/;
  if (!envRef.test(config.apiKey)) add('gateway.config.apiKey', 'Use a $NAME environment variable reference.');
  for (const [name, value] of Object.entries(config.headers)) {
    if (typeof value !== 'string' ||
        (/^(authorization|cookie|x-api-key)$/i.test(name) || /^[!$]/.test(value)) && !envRef.test(value)) {
      add('gateway.config.headers', 'Use string header values and $NAME references for credentials.');
      break;
    }
  }
  if (!model.input.length || model.input.some((value) => !['text','image'].includes(value))) {
    add('gateway.config.models.0.input', 'Declare text or image input.');
  }
  if (model.maxTokens > model.contextWindow) {
    add('gateway.config.models.0.maxTokens', 'The output limit must fit within the model context window.');
  }
  const limits = {
    temperature: (value) => Number.isFinite(value) && value >= 0 && value <= 2,
    top_p: (value) => Number.isFinite(value) && value > 0 && value <= 1,
    top_k: (value) => Number.isSafeInteger(value) && value >= -1,
    seed: Number.isSafeInteger,
    skip_special_tokens: (value) => typeof value === 'boolean',
  };
  if (Object.entries(model.samplingParams).some(([key, value]) =>
    !own(limits, key) || (value !== null && !limits[key](value)))) {
    add('gateway.config.models.0.samplingParams', `Use supported sampling parameters with valid values: ${Object.keys(limits).join(', ')}.`);
  }
  if (draft.pi.compaction.enabled && draft.pi.compaction.reserveTokens >= model.contextWindow) {
    add('pi.compaction.reserveTokens', 'The compaction reserve must be smaller than the context window.');
  }
}

function validateGene(w, enabled, included, add) {
  const b = w.inference_budget;
  const {tools, task, grading} = w.experiment;
  if (task.proposal_budget_fraction !== grading.options.metrics.budget_fraction) {
    add(PROPOSAL_BUDGET, 'The proposal budget must match the Diana budget fraction.');
  }
  if (!/^[1-9][0-9]*[kKmMgG]$/.test(grading.options.sandbox.memory)) {
    add(`${GRADING_OPTIONS}.sandbox.memory`, 'Enter a positive size with a unit, for example 512m or 1g.');
  }
  for (const key of ['total_candidate_cells','max_state_calls','max_cells_per_candidate']) {
    if (!Number.isSafeInteger(b[key]) || b[key] < 1) add(`workflow.inference_budget.${key}`, 'Enter a positive integer.');
  }
  if (!Number.isSafeInteger(w.inputs.cells_per_perturbation) || w.inputs.cells_per_perturbation < 1) {
    add('workflow.inputs.cells_per_perturbation', 'Enter a positive integer.');
  }
  if (task.rounds !== b.max_state_calls) add('workflow.experiment.task.rounds', 'Match max_state_calls, including the scout call.');
  if (b.seed_schedule.length !== b.max_state_calls || new Set(b.seed_schedule).size !== b.seed_schedule.length ||
    b.seed_schedule.some((seed) => !Number.isSafeInteger(seed) || seed < 0)) {
    add('workflow.inference_budget.seed_schedule', 'Supply one distinct, non-negative seed per STATE call.');
  }
  if (w.inputs.cells_per_perturbation > b.max_cells_per_candidate) {
    add('workflow.inference_budget.max_cells_per_candidate', 'The per-candidate cap must cover a single allocation.');
  }
  if (!enabled.research_protocol && tools.some((tool) => catalog.researchTools.includes(tool))) {
    add('enabled.research_protocol', 'Research recording tools require research_protocol.');
  }
  if (!tools.includes('state_predict')) add('workflow.experiment.tools', 'Adaptive Gene Discovery requires state_predict.');
  if (tools.includes('bio_database_retrieve') !== enabled.retrieval) add('enabled.retrieval', 'Enable retrieval and its bio_database_retrieve tool together.');
  if (tools.some((id) => catalog.analysisTools.includes(id)) !== enabled.analysis) {
    add('enabled.analysis', 'Enable analysis and its tool bindings together.');
  }
  if (enabled.analysis) {
    const a = w.analysis;
    if (!/^.+@sha256:[a-f0-9]{64}$/.test(a.image)) add('workflow.analysis.image', 'Use a digest-pinned image reference.');
    for (const [path, value] of Object.entries({'max_result_bytes': a.max_result_bytes,
      'pathway_profile.genes_per_direction': a.pathway_profile.genes_per_direction,
      'pathway_profile.min_overlap': a.pathway_profile.min_overlap})) {
      if (!Number.isSafeInteger(value) || value <= 0) add(`workflow.analysis.${path}`, 'Enter a positive integer.');
    }
    const {gene_sets: sets, universe_gene_ids: ids} = a.pathway_profile;
    const universe = new Set(ids);
    if (universe.size < 2 || ids.some((id) => typeof id !== 'string' || !id.trim())) {
      add('workflow.analysis.pathway_profile.universe_gene_ids', 'Include at least two non-empty IDs.');
    }
    const groups = Object.entries(sets);
    if (!groups.length || groups.some(([key, values]) => !key.trim() || !Array.isArray(values) ||
      !values.length || values.some((value) => !universe.has(value)))) {
      add('workflow.analysis.pathway_profile.gene_sets', 'Supply non-empty sets whose members appear in universe_gene_ids.');
    }
  }
  if (enabled.target_scoring && (!w.target_scoring.alphas.length ||
    w.target_scoring.alphas.some((value) => !Number.isFinite(value) || value <= 0))) {
    add('workflow.target_scoring.alphas', 'Enter a non-empty array of positive numbers.');
  }
  if (!enabled.retrieval) return;
  if (!Object.values(included).some(Boolean)) add('included.pubmed', 'Enable at least one retrieval source.');
  if (!Number.isSafeInteger(w.retrieval.species) || w.retrieval.species < 1) {
    add('workflow.retrieval.species', 'Enter a positive integer.');
  }
  if (!/^[A-Za-z0-9][A-Za-z0-9_.-]{0,79}$/.test(w.retrieval.probe_candidate)) {
    add('workflow.retrieval.probe_candidate', 'The probe ID must match the source identifier format.');
  }
  for (const [name, source] of Object.entries(w.retrieval.sources)) {
    if (!included[name]) continue;
    const prefix = `workflow.retrieval.sources.${name}`;
    const ceiling = name === 'pubmed' && source.api_key_env ? 10 : catalog.rateCeilings[name];
    if (!(source.requests_per_second > 0 && source.requests_per_second <= ceiling)) {
      add(`${prefix}.requests_per_second`, `The rate must be greater than 0 and at most ${ceiling} requests per second.`);
    }
    if (source.api_key_env !== null && !/^[_\p{ID_Start}][_\p{ID_Continue}]*$/u.test(source.api_key_env)) {
      add(`${prefix}.api_key_env`, 'Enter an environment variable name.');
    }
  }
}

function fieldList(draft, path) {
  const value = read(draft, path);
  if (!objectValue(value) || fieldMeta[path]?.type === 'object') return [descriptor(path, value)];
  return Object.keys(value).flatMap((key) => fieldList(draft, `${path}.${key}`));
}

function section(title, paths, input, output, source = '') {
  return { title, paths, input, output, source };
}

const gatewaySection = section('Gateway', ['gateway.id','gateway.config.baseUrl','gateway.config.api',
  'gateway.config.apiKey','gateway.config.authHeader','gateway.config.headers','gateway.config.models.0'],
  'Pi Chat Completions request', 'Model responses and tool calls', 'pi/models.json');

const GENE = {
  task: section('Task and prompts', ['workflow.version','workflow.experiment.task','workflow.experiment.prompts'], 'Candidates, scout results, and accumulated evidence', 'AgentTask · system / prompt', 'examples/bio/config.py'),
  inputs: section('Inputs and STATE', ['workflow.inputs'], 'Dataset and model bindings', 'Frozen candidates, effects, and sandbox inputs', 'examples/bio/config.py'),
  agent: section('Agent and model', ['workflow.experiment.model','workflow.runtime.agent','workflow.runtime.session'], 'AgentTask → headless Pi', 'Model responses and tool calls', 'alphaapollo/reasoning/agents/external/agents/pi.py'),
  gateway: gatewaySection,
  tools: section('Tools and analysis', ['workflow.experiment.tools','enabled.analysis','workflow.analysis','enabled.research_protocol','workflow.research_protocol'], 'tool call → Bio MCP', 'Structured results, artifact references, and call records', 'examples/bio/tool_config.py'),
  retrieval: section('Database and cache', ['enabled.retrieval','workflow.retrieval'], 'Bio tools, HTTP, and SQLite', 'Source results, receipts, and JSON artifacts', 'alphaapollo/domains/bio/tools/database_retrieval.py'),
  evidence: section('Diana evaluation', [GRADING,'enabled.target_scoring','workflow.target_scoring'], 'Completed STATE calls and final ranking', 'Evidence and isolated evaluation results', 'examples/bio/gene_discovery.py'),
  budget: section('Inference budget', ['workflow.inference_budget'], 'Frozen candidates and STATE requests', 'Budget reservations, charges, and execution order', 'examples/bio/adaptive_vc.py'),
  pi: section('Pi context and retries', ['pi'], 'Conversation history, model usage, and network events', 'Summaries, retries, and request deadlines', 'pi/settings.json'),
  audit: section('Pi audit and Diana export', ['workflow.runtime.audit'], 'Pi requests, tool results, and compaction events', 'Local audit files and a Diana Research export', 'examples/bio/pi_audit.py'),
  workspace: section('Workspace and artifacts', ['workflow.output.directory'], 'MCP tool returns and artifact references', 'Session workspace, run artifacts, and traces', 'examples/bio/gene_discovery.py'),
  output: section('Run outputs', ['workflow.output','workflow.memory'], 'Validated responses, ledger, and logs', 'Run directory and persistence settings', 'examples/bio/config.py'),
};

const AGENT = {
  task: section('Task and prompts', ['workflow.version','workflow.candidates','workflow.public_evidence','workflow.prompts'], 'Public evidence and candidates', 'AgentTask · system / prompt', 'examples/bio/run_agent_only.py'),
  agent: section('Agent and model', ['workflow.agent','workflow.model','workflow.reasoning_effort','workflow.timeout_s'], 'AgentTask → headless Pi', 'Model responses and tool calls', 'examples/bio/run_agent_only.py'),
  gateway: gatewaySection,
  tools: section('Tool bindings', ['workflow.tools','workflow.tool_factory','workflow.tool_config'], 'Registered MCP schemas and call parameters', 'Tool results and artifact references', 'examples/bio/run_agent_only.py'),
  pi: GENE.pi,
  output: section('Output directory', ['workflow.output_directory'], 'Validated proposal and audit', 'solution.json and resolved-config.yaml', 'examples/bio/run_agent_only.py'),
};

const RANKING = {
  task: section('K562 tasks', ['workflow.version', 'workflow.workflow', 'workflow.dataset'], 'Complete TEST candidate and Hallmark axes', '50 tasks per split', 'examples/bio/frozen_ranking/evidence.py'),
  inputs: section('STATE and database evidence', ['workflow.evidence', 'workflow.training_manifest', 'workflow.evo2_enabled'], 'Frozen feature bank and TRAIN manifest', 'Verified evidence bindings', 'examples/bio/frozen_ranking/evidence.py'),
  splits: section('Split mappers and weights', Object.keys(catalog.ranking.splits).flatMap((key) => [
    `workflow.splits.${key}.candidate_index`, `workflow.splits.${key}.mapper`, `workflow.splits.${key}.database_weight`]),
    'Split candidate indexes, STATE mappers, and database weights', 'Complete frozen rankings', 'examples/bio/frozen_ranking/evidence.py'),
  agent: section('Pi execution and budget', ['workflow.runtime.model', 'workflow.runtime.pi_version', 'workflow.runtime.reasoning_effort',
    'workflow.runtime.served_checkpoint_revision', 'workflow.runtime.concurrency', 'workflow.runtime.timeout_s',
    'workflow.runtime.max_tool_attempts'],
    'Task → Pi → gateway', 'Evidence queries and finalization receipts', 'examples/bio/frozen_ranking/runtime.py'),
  gateway: gatewaySection,
  pi: GENE.pi,
  evidence: section('Diana per-task scores', Object.keys(catalog.ranking.evaluation).filter((key) => key !== 'diana_results_dir')
    .map((key) => `workflow.evaluation.${key}`), 'Sealed predictions and official labels', 'Per-task recall at the configured budget and FDR threshold', 'examples/bio/frozen_ranking/grading.py'),
  output: section('Outputs and Diana export', ['workflow.output_directory', 'workflow.runtime.audit', 'workflow.evaluation.diana_results_dir'],
    'Scores, task receipts, and Pi traces', 'Per-task records for Diana Research', 'examples/bio/frozen_ranking/grading.py'),
};

function sectionsFor(profile) {
  return {gene:GENE, agent:AGENT, ranking:RANKING}[profile];
}

function sectionFields(profile, draft, key) {
  const paths = sectionsFor(profile)[key].paths;
  if (key === 'retrieval') {
    const basic = Object.keys(draft.workflow.retrieval).filter((name) => name !== 'sources');
    return [...fieldList(draft, 'enabled.retrieval'),
      ...basic.flatMap((name) => fieldList(draft, `workflow.retrieval.${name}`)),
      ...Object.keys(draft.included).flatMap((source) => [
        ...fieldList(draft, `included.${source}`), ...fieldList(draft, `workflow.retrieval.sources.${source}`),
      ])];
  }
  return paths.flatMap((path) => fieldList(draft, path));
}

function allFields(profile, draft) {
  const fields = Object.keys(sectionsFor(profile)).flatMap((key) => sectionFields(profile, draft, key));
  return [...new Map(fields.map((field) => [field.path, field])).values()];
}
