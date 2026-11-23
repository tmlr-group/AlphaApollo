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
    note: 'mapper 必须匹配 TRAIN 清单和当前 split。数据库权重大于零时需同时提供该 split 的数据库读出。',
  })),
  {paths:['workflow.runtime.audit', 'workflow.output_directory', 'workflow.evaluation.diana_results_dir'],
    note:'开启审计会把 Pi 调用记录附到 Apollo 的逐题评分。其他方法只导出评分。'},
  {paths:[ROUND_PATH, CALLS_PATH, SEEDS_PATH], note:'STATE 总轮数包含 scout。每次调用需一个唯一 seed。'},
  {paths:['workflow.inputs.cells_per_perturbation', 'workflow.inference_budget.max_cells_per_candidate',
    'workflow.inference_budget.total_candidate_cells'], note:'每候选细胞数决定预算扣款。总额度还需覆盖冻结候选的 scout。'},
  {paths:[GRADING_BUDGET, 'workflow.experiment.task.proposal_top_k'],
    note:'未指定 top-k 时按评分比例推导。显式 top-k 继续生效。'},
  {paths:['gateway.config.models.0.contextWindow', 'gateway.config.models.0.maxTokens', 'pi.compaction.enabled',
    'pi.compaction.reserveTokens', 'pi.compaction.keepRecentTokens'],
    note:'模型窗口同时影响生成上限和 Pi 自动 compact。'},
  {paths:['gateway.id', 'gateway.config.models.0.id', 'gateway.config.baseUrl'],
    note:'provider 与模型 ID 同步到工作流，网关地址需提供同一模型。'},
  {paths:[TOOL_LIST, 'enabled.analysis', 'workflow.analysis.image', 'enabled.research_protocol',
    'workflow.research_protocol.max_tool_calls_per_inference', 'enabled.retrieval'],
    note:'工具选择决定绑定需求，研究记录启用后共用每轮工具预算。'},
  {paths:['enabled.retrieval', 'workflow.retrieval.mode', 'workflow.retrieval.cache_dir', 'workflow.retrieval.cache_ttl_s'],
    note:'Replay 依赖已有缓存。TTL 只在 Live 模式生效。'},
  {paths:['workflow.runtime.audit.enabled', 'workflow.runtime.audit.directory',
    'workflow.runtime.audit.diana_results_dir', 'workflow.output.directory'],
    note:'审计默认写到 run 目录。Diana 导出目录应与 Research 读取目录一致。'},
  {paths:['workflow.runtime.agent', 'workflow.runtime.session.timeout_s', 'workflow.timeout_s',
    'pi.retry.provider.timeoutMs', 'pi.httpIdleTimeoutMs'],
    note:'工作流会话超时覆盖整个 Pi 进程。HTTP 和 provider 超时在会话内生效。'},
  {paths:['workflow.tools', 'workflow.tool_factory', 'workflow.tool_config'],
    note:'配置 Agent-only 工具时需要同时绑定 factory 和 config。'},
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
      title: '对齐 seed 表', detail: '保留有效 seed 的原顺序，补齐或裁剪到 STATE 调用数。'});
  }
  const cells = draft.workflow.inputs.cells_per_perturbation;
  if (paths.has('workflow.inference_budget.max_cells_per_candidate') && Number.isSafeInteger(cells)
      && cells > draft.workflow.inference_budget.max_cells_per_candidate) {
    suggestions.push({path:'workflow.inference_budget.max_cells_per_candidate', value:cells,
      title:'按单次分配提高每候选上限', detail:'把上限对齐到每候选细胞数。总细胞预算需单独检查。'});
  }
  const tools = read(draft, TOOL_LIST);
  if (paths.has('enabled.analysis') && draft.enabled.analysis
      && catalog.analysisTools.includes('response_matrix_inspect')
      && !tools.some((tool) => catalog.analysisTools.includes(tool))) {
    suggestions.push({path: TOOL_LIST, value: [...tools, 'response_matrix_inspect'],
      title: '添加矩阵检查工具', detail: '添加只读的 response_matrix_inspect，仍需填写分析绑定。'});
  }
  return suggestions;
}

const genePresets = {
  replay: {title:'仅从缓存读取', detail:'启用检索并切到 replay。目标机器需有对应 SQLite 缓存。',
    edits:[['enabled.retrieval', true], ['workflow.retrieval.mode', 'replay']]},
  live: {title:'实时检索', detail:'启用检索并切到 live。过期或未命中时按来源限速请求。',
    edits:[['enabled.retrieval', true], ['workflow.retrieval.mode', 'live']]},
  protocol: {title:'开启研究记录', detail:'打开 research protocol。用配置的每轮工具次数控制调用。',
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
