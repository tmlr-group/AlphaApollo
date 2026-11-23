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
function merge(extra, main) {
  const entries = Object.entries(main).map(([key, value]) => [key,
    objectValue(extra[key]) && objectValue(value) ? merge(extra[key], value) : value]);
  return Object.fromEntries([...Object.entries(extra), ...entries]);
}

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
  const pi = clone(catalog.pi);
  const gateway = clone(catalog.gateway);
  if (profile === 'ranking') {
    enabled.legacy = Object.values(workflow.splits).every((split) => split.legacy_predictions);
    for (const [split, binding] of Object.entries(workflow.splits)) {
      binding.legacy_predictions ??= {path: `./assets/${split}-legacy.npz`, sha256:''};
    }
    pi.compaction.enabled = false;
    pi.retry.maxRetries = 1;
    gateway.config.models[0].samplingParams = {temperature:1, top_p:0.95};
  }
  return {workflow, enabled, included, pi, piExtra: {}, gateway};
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
  if (profile === 'ranking') {
    name = 'frozen-ranking.yaml';
    if (!draft.enabled.legacy) {
      for (const split of Object.values(workflow.splits)) split.legacy_predictions = null;
    }
  }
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
  if (pi.websocketConnectTimeoutMs === null) delete pi.websocketConnectTimeoutMs;
  const json = (value) => JSON.stringify(value, null, 2) + '\n';
  return {
    [name]: yaml,
    'settings.json': json(merge(draft.piExtra, pi)),
    'models.json': json({providers: {[draft.gateway.id]: draft.gateway.config}}),
  };
}

const fieldMeta = {
  'workflow.workflow': {locked:true},
  'workflow.dataset': {locked:true},
  'workflow.evo2_enabled': {locked:true, hint:'本方案关闭 Evo2。历史融合分数可作为对照导入。'},
  'workflow.runtime.pi_version': {locked:true},
  'workflow.runtime.reasoning_effort': {locked:true},
  'workflow.runtime.model': {locked:true, hint:'与 vLLM 网关中的 Pi provider 和模型 ID 同步。'},
  'workflow.runtime.concurrency': {min:1, max:128, integer:true},
  'workflow.runtime.timeout_s': {min:0, exclusive:true},
  'workflow.runtime.max_tool_attempts': {min:3, max:32, integer:true},
  'workflow.evaluation.parquet_member': {nullable:true, hint:'输入为 ZIP 时填写成员路径。输入为 Parquet 时留空。'},
  'workflow.evaluation.diana_results_dir': {nullable:true},
  'workflow.evaluation.hit_fraction': {min:0, exclusive:true, max:1},
  'workflow.evaluation.budget_fraction': {min:0, exclusive:true, max:1},
  'workflow.evaluation.fdr_target': {min:0, max:1},
  'workflow.evaluation.tie_permutations': {min:1, integer:true},
  'workflow.evaluation.tie_seed': {min:0, integer:true},
  'workflow.version': { locked: true, hint: '当前入口固定的格式版本。' },
  'workflow.experiment.task.type': { locked: true },
  [`${GRADING}.type`]: {locked:true, hint:'Gene Discovery 使用 Diana 的 PerturbHD 评分协议。'},
  [GRADING_BUDGET]: {min:0, exclusive:true, max:1, hint:'比例。同步到任务提案，默认 top-k 按候选数 × 比例向上取整。'},
  [`${GRADING_OPTIONS}.metrics.fdr_target`]: {min:0, max:1, hint:'比例。终局评估使用这个 FDR 阈值。'},
  [`${GRADING_OPTIONS}.validation.max_calls`]: {min:1, integer:true, hint:'允许的评估次数上限。Adaptive 入口在终局批量评估一次。'},
  [`${GRADING_OPTIONS}.sandbox.entrypoint`]: {locked:true, hint:'由受保护的 evaluator 镜像固定。'},
  [`${GRADING_OPTIONS}.sandbox.timeout_seconds`]: {min:0, exclusive:true, hint:'单次评估的超时，单位秒。'},
  [`${GRADING_OPTIONS}.sandbox.max_input_bytes`]: {min:1, integer:true, hint:'送给 evaluator 的最大 JSON 字节数。'},
  [`${GRADING_OPTIONS}.sandbox.max_output_bytes`]: {min:1, integer:true, hint:'允许 evaluator 返回的最大字节数。'},
  [`${GRADING_OPTIONS}.sandbox.memory`]: {hint:'容器内存上限，例如 512m 或 1g。'},
  [`${GRADING_OPTIONS}.sandbox.pids_limit`]: {min:1, integer:true, hint:'评估容器的进程数上限。'},
  [PROPOSAL_BUDGET]: {locked:true, hint:'由 Diana 评估的 budget_fraction 同步。'},
  'workflow.experiment.task.proposal_top_k': {type: 'number', nullable: true, min: 1, integer: true, hint: '留空按照评分预算推导。'},
  'workflow.runtime.agent': { locked: true, hint: '使用原生 Pi，通过独立的 models.json 绑定 vLLM。' },
  'workflow.agent': { locked: true, hint: '使用原生 Pi，通过独立的 models.json 绑定 vLLM。' },
  'workflow.experiment.model.name': { locked: true, hint: '在 vLLM 网关组件编辑 provider 和模型 ID。' },
  'workflow.model': { locked: true, hint: '在 vLLM 网关组件编辑 provider 和模型 ID。' },
  'workflow.runtime.audit.enabled': {hint: '为每个 Pi 会话保留请求、工具结果和 compact 原始事件。'},
  'workflow.runtime.audit.directory': {nullable: true, hint: '留空使用 run 目录下的 pi-audit。自定义目录须由当前用户拥有，权限为 0700。'},
  'workflow.runtime.audit.diana_results_dir': {nullable: true, hint: '填写 Diana 的 results 根目录。留空只保存本地审计。Langfuse 在 Diana 内发布。'},
  'workflow.runtime.session.timeout_s': { min: 0, exclusive: true, hint: '秒。外部 Pi 进程的整体时限。' },
  'workflow.timeout_s': { min: 0, exclusive: true, hint: '秒。外部 Pi 进程的整体时限。' },
  'workflow.inputs.dataset_id': { choices: [...new Set([catalog.gene.inputs.dataset_id, ...catalog.datasets])] },
  'workflow.inputs.gpu': { hint: '设备字符串，或由目标环境变量传入。' },
  'workflow.memory.mode': { locked: true, hint: 'adaptive Gene Discovery 固定 off。' },
  'workflow.memory.profile': { choices: catalog.memoryProfiles, hint: 'memory 关闭时不参与运行。' },
  'workflow.memory.cross_run': { locked: true },
  'workflow.memory.backend': { locked: true },
  'workflow.memory.backend_config': { locked: true },
  'workflow.retrieval.mode': { choices: ['live', 'replay'], hint: 'replay 只查已有缓存，忽略 TTL。' },
  'workflow.retrieval.timeout_s': { min: 0, exclusive: true, max: 60, hint: '秒。数据库 HTTP 请求超时。' },
  'workflow.retrieval.cache_ttl_s': { min: 0, exclusive: true, hint: '秒。仅用于 live 缓存有效期。' },
  'workflow.retrieval.max_retry_delay_s': { min: 0, exclusive: true, max: 60, hint: '秒。超过此延迟上限时结束重试。' },
  'workflow.retrieval.max_attempts': { min: 1, max: 5, integer: true },
  'workflow.research_protocol.name': { locked: true },
  'workflow.research_protocol.max_tool_calls_per_inference': { min: 3, max: 1000, integer: true },
  'workflow.target_scoring.method': { locked: true, hint: '启用此块时，当前加载器只接受 train_ridge。' },
  'workflow.target_scoring.alphas': { hint: '正数数组。最终输出保留完整数组。' },
  'workflow.public_evidence': {type: 'object', hint: '本地 JSON 对象，作为公开证据放进 AgentTask。'},
  'workflow.tool_factory': { nullable: true, hint: '受信任的 module:factory。只有启用工具时填写。' },
  'workflow.tool_config': { nullable: true, hint: 'factory 使用的绑定文件。路径相对于 YAML。' },
  'workflow.analysis.pathway_profile.gene_sets': {type: 'object', hint: 'JSON 对象。值是 ID 数组。示例仅作占位。'},
  'workflow.analysis.image': {hint: '启用分析时填写真实镜像名及 SHA-256 digest。'},
  'pi.httpIdleTimeoutMs': { min: 0, integer: true, hint: '毫秒。Pi HTTP 流的空闲超时。' },
  'pi.websocketConnectTimeoutMs': { type: 'number', nullable: true, min: 0, integer: true, hint: '毫秒。留空沿用原生默认。' },
  'pi.retry.provider.timeoutMs': { type: 'number', nullable: true, min: 0, integer: true, hint: '毫秒。留空沿用 provider 默认。' },
  'pi.retry.provider.maxRetries': { type: 'number', nullable: true, min: 0, integer: true, hint: '留空沿用 provider 默认。' },
  'pi.compaction.reserveTokens': { min: 0, integer: true, hint: '阈值为 contextWindow 减去此值。' },
  'pi.compaction.keepRecentTokens': { min: 0, integer: true, hint: '切点选择保留的近端历史目标。' },
  'piExtra': { type: 'object', hint: 'Pi 原生 Settings 的额外字段。表单中的同名值优先。' },
  'gateway.id': { hint: 'Pi provider 的名称。修改后同步工作流中的模型引用。' },
  'gateway.config.baseUrl': { hint: 'AlphaCore 共享网关地址。在目标机器使用 QPOOL_URL，并追加 /v1。' },
  'gateway.config.api': { locked: true, hint: 'vLLM 的 OpenAI Chat Completions 接口。' },
  'gateway.config.apiKey': { hint: '填写 $环境变量名，例如 $POOL_API_KEY。' },
  'gateway.config.headers': { type: 'object', hint: 'X-Conversation-ID 默认跟踪当前 Pi 调用。' },
  'gateway.config.models.0.id': { hint: '目标网关 /v1/models 返回的模型 ID。' },
  'gateway.config.models.0.contextWindow': { min: 1, integer: true, hint: 'Pi 客户端上下文窗口，单位 tokens。' },
  'gateway.config.models.0.maxTokens': { min: 1, integer: true, hint: '一次生成的输出上限，单位 tokens。' },
  'gateway.config.models.0.samplingParams': { type: 'object', hint: 'vLLM 的采样参数，例如 temperature 和 top_p。' },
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
    if (field === 'requests_per_second') meta.hint = `默认上限 ${catalog.rateCeilings[source]} req/s${source === 'pubmed' ? '。配置环境变量后为 10。' : '。'}`;
    if (field === 'usage') meta.choices = ['', 'academic', 'licensed'];
    if (['usage', 'api_key_env', 'license_reference'].includes(field)) meta.nullable = true;
    if ((field === 'api_key_env' && source !== 'pubmed') ||
      (['usage', 'license_reference', 'license_accepted'].includes(field) && source !== 'kegg')) {
      meta.locked = true;
      meta.hint = '此来源的加载器固定该值。';
    }
  }
  if (value === null) meta.nullable ??= true;
  meta.type ??= Array.isArray(value) ? 'array' : typeof value === 'boolean' ? 'boolean'
    : typeof value === 'number' ? 'number' : 'text';
  return { path, ...meta };
}

function fieldIsActive(draft, path) {
  if (path.includes('.legacy_predictions.') && !draft.enabled.legacy) return false;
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
  const {workflow: w, pi, enabled, included} = draft;
  const activeFields = allFields(profile, draft);
  for (const [path, text] of parseErrors) {
    if (ready(path) && activeFields.some((field) => field.path === path)) add(path, text);
  }
  for (const field of activeFields.filter(({path, locked}) => !locked && ready(path))) {
    const value = read(draft, field.path);
    if (value === null && field.nullable) continue;
    if ((field.type === 'text' || field.type === 'textarea') && (!value || !value.trim())) {
      add(field.path, '填写非空内容。');
    }
    if (field.type === 'number' && (!Number.isFinite(value) ||
      (field.integer && !Number.isSafeInteger(value)) ||
      (field.min !== undefined && (field.exclusive ? value <= field.min : value < field.min)) ||
      (field.max !== undefined && value > field.max))) add(field.path, '数值超出允许范围。');
  }

  if (profile === 'ranking') {
    for (const {path} of activeFields) {
      if (ready(path) && /(?:sha256|scorer_sha256)$/.test(path) && !/^[a-f0-9]{64}$/.test(read(draft, path))) {
        add(path, '填写对应文件的 64 位 SHA-256。');
      }
    }
    validateGateway(draft, add);
    return issues;
  }
  const toolPath = profile === 'gene' ? 'workflow.experiment.tools' : 'workflow.tools';
  const tools = read(draft, toolPath);
  const toolOptions = profile === 'gene' ? catalog.geneTools : catalog.agentTools;
  if (new Set(tools).size !== tools.length || tools.some((id) => !toolOptions.includes(id))) {
    add(toolPath, '使用本入口支持且不重复的工具 ID。');
  }
  if (profile === 'gene') validateGene(w, enabled, included, add);
  else {
    if (!w.candidates.length || new Set(w.candidates).size !== w.candidates.length ||
      w.candidates.some((id) => typeof id !== 'string' || !id.trim())) {
      add('workflow.candidates', '候选需要非空、唯一的字符串 ID。');
    }
    if (tools.length ? !w.tool_factory || !w.tool_config : w.tool_factory !== null || w.tool_config !== null) {
      add('workflow.tool_factory', '启用工具时需同时填写 factory 和 config，否则两个字段留空。');
    }
  }
  const prompts = profile === 'gene' ? w.experiment.prompts : w.prompts;
  const variables = new Set([...prompts.user_template.matchAll(/(?<!\{)\{(\w+)\}(?!\})/g)].map((match) => match[1]));
  const required = ['instruction','memory_contract','scratchpad_contract','output_contract','payload'];
  if (variables.size !== required.length || required.some((name) => !variables.has(name))) {
    add(profile === 'gene' ? 'workflow.experiment.prompts.user_template' : 'workflow.prompts.user_template',
      `模板需使用 ${required.join('、')} 这些占位符。`);
  }
  for (const path of ['retry.maxRetries','retry.baseDelayMs','retry.provider.maxRetryDelayMs']) {
    const value = read(pi, path);
    if (!Number.isSafeInteger(value) || value < 0) add(`pi.${path}`, '填写非负整数。');
  }
  validateGateway(draft, add);
  return [...new Map(issues.map((issue) => [`${issue.path}:${issue.text}`, issue])).values()];
}

function validateGateway(draft, add) {
  const {id, config} = draft.gateway;
  const model = config.models[0];
  if (!/^[A-Za-z0-9][A-Za-z0-9._-]*$/.test(id)) {
    add('gateway.id', '填写 Pi provider 名称，使用字母、数字、连字符、点或下划线。');
  }
  try {
    const url = new URL(config.baseUrl);
    if (!['http:','https:'].includes(url.protocol) || !/\/v1\/?$/.test(url.pathname)
        || url.username || url.password || url.search || url.hash) throw Error('Invalid base URL');
  } catch {
    add('gateway.config.baseUrl', '填写以 /v1 结尾的 HTTP(S) 网关地址。');
  }
  const envRef = /^\$[A-Za-z_][A-Za-z_0-9]*$/;
  if (!envRef.test(config.apiKey)) add('gateway.config.apiKey', '只填写 $环境变量引用。');
  for (const [name, value] of Object.entries(config.headers)) {
    if (typeof value !== 'string' || (/^(authorization|cookie|x-api-key)$/i.test(name) && !envRef.test(value))) {
      add('gateway.config.headers', '请求头值使用字符串，认证头只用 $环境变量引用。');
      break;
    }
  }
  if (!model.input.length || model.input.some((value) => !['text','image'].includes(value))) {
    add('gateway.config.models.0.input', '声明 text 或 image 输入类型。');
  }
  if (model.maxTokens > model.contextWindow) {
    add('gateway.config.models.0.maxTokens', '输出上限不能超过模型窗口。');
  }
  if (draft.pi.compaction.enabled && draft.pi.compaction.reserveTokens >= model.contextWindow) {
    add('pi.compaction.reserveTokens', '摘要预留必须小于模型窗口。');
  }
}

function validateGene(w, enabled, included, add) {
  const b = w.inference_budget;
  const {tools, task, grading} = w.experiment;
  if (task.proposal_budget_fraction !== grading.options.metrics.budget_fraction) {
    add(PROPOSAL_BUDGET, '提案预算必须与 Diana 评分比例一致。');
  }
  if (!/^[1-9][0-9]*[kKmMgG]$/.test(grading.options.sandbox.memory)) {
    add(`${GRADING_OPTIONS}.sandbox.memory`, '填写带单位的正整数，例如 512m 或 1g。');
  }
  for (const key of ['total_candidate_cells','max_state_calls','max_cells_per_candidate']) {
    if (!Number.isSafeInteger(b[key]) || b[key] < 1) add(`workflow.inference_budget.${key}`, '填写正整数。');
  }
  if (!Number.isSafeInteger(w.inputs.cells_per_perturbation) || w.inputs.cells_per_perturbation < 1) {
    add('workflow.inputs.cells_per_perturbation', '填写正整数。');
  }
  if (task.rounds !== b.max_state_calls) add('workflow.experiment.task.rounds', '必须等于 max_state_calls，包含 scout。');
  if (b.seed_schedule.length !== b.max_state_calls || new Set(b.seed_schedule).size !== b.seed_schedule.length ||
    b.seed_schedule.some((seed) => !Number.isSafeInteger(seed) || seed < 0)) {
    add('workflow.inference_budget.seed_schedule', '每次 STATE 调用需一个唯一的非负整数。');
  }
  if (w.inputs.cells_per_perturbation > b.max_cells_per_candidate) {
    add('workflow.inference_budget.max_cells_per_candidate', '单候选上限需要覆盖一次分配。');
  }
  if (!enabled.research_protocol && tools.some((tool) => catalog.researchTools.includes(tool))) {
    add('enabled.research_protocol', '研究记录工具需要启用 research_protocol。');
  }
  if (!tools.includes('state_predict')) add('workflow.experiment.tools', 'adaptive 入口需要 state_predict。');
  if (tools.includes('bio_database_retrieve') !== enabled.retrieval) add('enabled.retrieval', '需与工具清单里的 bio_database_retrieve 同时启用或关闭。');
  if (tools.some((id) => catalog.analysisTools.includes(id)) !== enabled.analysis) {
    add('enabled.analysis', '需与工具清单里的分析类工具同时启用或关闭。');
  }
  if (enabled.analysis) {
    const a = w.analysis;
    if (!/^.+@sha256:[a-f0-9]{64}$/.test(a.image)) add('workflow.analysis.image', '使用带 SHA-256 digest 的镜像名。');
    for (const [path, value] of Object.entries({'max_result_bytes': a.max_result_bytes,
      'pathway_profile.genes_per_direction': a.pathway_profile.genes_per_direction,
      'pathway_profile.min_overlap': a.pathway_profile.min_overlap})) {
      if (!Number.isSafeInteger(value) || value <= 0) add(`workflow.analysis.${path}`, '填写正整数。');
    }
    const {gene_sets: sets, universe_gene_ids: ids} = a.pathway_profile;
    const universe = new Set(ids);
    if (universe.size < 2 || ids.some((id) => typeof id !== 'string' || !id.trim())) {
      add('workflow.analysis.pathway_profile.universe_gene_ids', '至少包含两个非空 ID。');
    }
    const groups = Object.entries(sets);
    if (!groups.length || groups.some(([key, values]) => !key.trim() || !Array.isArray(values) ||
      !values.length || values.some((value) => !universe.has(value)))) {
      add('workflow.analysis.pathway_profile.gene_sets', '需要非空集合，成员必须属于 universe_gene_ids。');
    }
  }
  if (enabled.target_scoring && (!w.target_scoring.alphas.length ||
    w.target_scoring.alphas.some((value) => !Number.isFinite(value) || value <= 0))) {
    add('workflow.target_scoring.alphas', '填写非空的正数数组。');
  }
  if (!enabled.retrieval) return;
  if (!Object.values(included).some(Boolean)) add('included.pubmed', 'retrieval 至少需要一个来源条目。');
  if (!Number.isSafeInteger(w.retrieval.species) || w.retrieval.species < 1) {
    add('workflow.retrieval.species', '填写正整数。');
  }
  if (!/^[A-Za-z0-9][A-Za-z0-9_.-]{0,79}$/.test(w.retrieval.probe_candidate)) {
    add('workflow.retrieval.probe_candidate', '探测 ID 须匹配来源配置的 ID 格式。');
  }
  for (const [name, source] of Object.entries(w.retrieval.sources)) {
    if (!included[name]) continue;
    const prefix = `workflow.retrieval.sources.${name}`;
    const ceiling = name === 'pubmed' && source.api_key_env ? 10 : catalog.rateCeilings[name];
    if (!(source.requests_per_second > 0 && source.requests_per_second <= ceiling)) {
      add(`${prefix}.requests_per_second`, `限速需大于 0 且不超过 ${ceiling} req/s。`);
    }
    if (source.api_key_env !== null && !/^[_\p{ID_Start}][_\p{ID_Continue}]*$/u.test(source.api_key_env)) {
      add(`${prefix}.api_key_env`, '填写环境变量名。');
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

const gatewaySection = section('vLLM 网关', ['gateway.id','gateway.config.baseUrl','gateway.config.api',
  'gateway.config.apiKey','gateway.config.authHeader','gateway.config.headers','gateway.config.models.0'],
  'Pi Chat Completions 请求', 'Qwen/vLLM 响应与工具调用', 'examples/bio/configs/pi_qwen_models.json');

const GENE = {
  task: section('任务与提示', ['workflow.version','workflow.experiment.task','workflow.experiment.prompts'], '候选、scout 和累计证据', 'AgentTask · system / prompt', 'examples/bio/config.py'),
  inputs: section('输入与 STATE', ['workflow.inputs'], '发布的数据和模型身份', '冻结候选、值与沙箱输入', 'examples/bio/config.py'),
  agent: section('Agent 与模型', ['workflow.experiment.model','workflow.runtime.agent','workflow.runtime.session'], 'AgentTask → headless Pi', 'Qwen/vLLM 生成与工具调用', 'alphaapollo/reasoning/agents/external/agents/pi.py'),
  gateway: gatewaySection,
  tools: section('工具与分析', ['workflow.experiment.tools','enabled.analysis','workflow.analysis','enabled.research_protocol','workflow.research_protocol'], 'tool call → Bio MCP', '结构化结果、产物引用和调用记录', 'examples/bio/tool_config.py'),
  retrieval: section('数据库与缓存', ['enabled.retrieval','workflow.retrieval'], 'Bio 工具 → HTTP 与 SQLite', '来源结果、回执和 JSON 产物', 'alphaapollo/domains/bio/tools/database_retrieval.py'),
  evidence: section('Diana 评估', [GRADING,'enabled.target_scoring','workflow.target_scoring'], '已完成 STATE 调用和最终排名', '累计证据与隔离评估结果', 'examples/bio/gene_discovery.py'),
  budget: section('推理预算', ['workflow.inference_budget'], '冻结候选和 STATE 请求', '预算预留、扣款和执行顺序', 'examples/bio/adaptive_vc.py'),
  pi: section('Pi 上下文与重试', ['pi','piExtra'], '当前历史、模型 usage 和网络事件', '摘要、重试及请求时限', 'Pi 0.84.1 · settings.json'),
  audit: section('Pi 审计与 Diana', ['workflow.runtime.audit'], 'Pi 请求、工具结果和 compact', '本地审计 → Diana Research → Langfuse 索引', 'examples/bio/pi_audit.py'),
  workspace: section('工作区与产物', ['workflow.output.directory'], 'MCP 工具返回与产物引用', '会话工作目录、run 产物和轨迹', 'examples/bio/gene_discovery.py'),
  output: section('运行归档', ['workflow.output','workflow.memory'], '已验证响应、账本和日志', 'run 目录和此入口允许的持久化方式', 'examples/bio/config.py'),
};

const AGENT = {
  task: section('任务与提示', ['workflow.version','workflow.candidates','workflow.public_evidence','workflow.prompts'], '公开证据和候选', 'AgentTask · system / prompt', 'examples/bio/run_agent_only.py'),
  agent: section('Agent 与模型', ['workflow.agent','workflow.model','workflow.reasoning_effort','workflow.timeout_s'], 'AgentTask → headless Pi', 'Qwen/vLLM 生成与工具调用', 'examples/bio/run_agent_only.py'),
  gateway: gatewaySection,
  tools: section('工具绑定', ['workflow.tools','workflow.tool_factory','workflow.tool_config'], '已注册的 MCP schema 和调用参数', '工具结果和产物引用', 'examples/bio/run_agent_only.py'),
  pi: GENE.pi,
  output: section('输出目录', ['workflow.output_directory'], '校验后的提案和审计', 'solution.json 和 resolved-config.yaml', 'examples/bio/run_agent_only.py'),
};

const RANKING = {
  task: section('K562 任务', ['workflow.version', 'workflow.workflow', 'workflow.dataset'], '完整 TEST 候选和 Hallmark', '每个 split 50 题', 'examples/bio/frozen_ranking/evidence.py'),
  inputs: section('STATE 与数据库证据', ['workflow.evidence', 'workflow.training_manifest', 'workflow.evo2_enabled'], '冻结特征 bank 和 TRAIN 清单', '哈希校验后的证据引用', 'examples/bio/frozen_ranking/evidence.py'),
  splits: section('Split mapper 与权重', Object.keys(catalog.ranking.splits).flatMap((key) => [
    `workflow.splits.${key}.candidate_index`, `workflow.splits.${key}.mapper`, `workflow.splits.${key}.database_weight`]),
    'split 候选索引、STATE mapper 和数据库权重', '冻结的完整排名', 'examples/bio/frozen_ranking/evidence.py'),
  agent: section('Pi 与执行预算', ['workflow.runtime.model', 'workflow.runtime.pi_version', 'workflow.runtime.reasoning_effort',
    'workflow.runtime.concurrency', 'workflow.runtime.timeout_s', 'workflow.runtime.max_tool_attempts'],
    'Task → Pi → Qwen', '证据查询及提交回执', 'examples/bio/frozen_ranking/runtime.py'),
  gateway: gatewaySection,
  pi: {...GENE.pi, source:'Pi 1.5.0 · settings.json'},
  legacy: section('旧方案对照', ['enabled.legacy', ...Object.keys(catalog.ranking.splits).map((key) => `workflow.splits.${key}.legacy_predictions`)],
    '三个 split 的封存旧预测', 'STATE-only、原融合、STATE 前排保护版', 'examples/bio/frozen_ranking/evidence.py'),
  evidence: section('Diana 逐题评分', Object.keys(catalog.ranking.evaluation).filter((key) => key !== 'diana_results_dir')
    .map((key) => `workflow.evaluation.${key}`), '封存预测和官方标签', '按配置预算和 FDR 阈值计算的逐题 Recall', 'examples/bio/frozen_ranking/grading.py'),
  output: section('运行归档与 Diana 导出', ['workflow.output_directory', 'workflow.runtime.audit', 'workflow.evaluation.diana_results_dir'],
    '评分、任务回执和 Pi 轨迹', 'Diana Research 可读的逐题记录', 'examples/bio/frozen_ranking/grading.py'),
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
