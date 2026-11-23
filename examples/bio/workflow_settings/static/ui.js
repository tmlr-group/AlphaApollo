const $ = (id) => document.getElementById(id);
function element(tag, text, attrs = {}) {
  const node = document.createElement(tag);
  if (text !== null) node.textContent = text;
  for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
  return node;
}
const profiles = ['ranking', 'gene', 'agent'];
const drafts = Object.fromEntries(profiles.map((profile) => [profile, fresh(profile)]));
const baselines = Object.fromEntries(profiles.map((profile) => [profile, fresh(profile)]));
const openGroups = new Map();
const pending = Object.fromEntries(profiles.map((profile) => [profile, new Map()]));
const parseErrors = Object.fromEntries(profiles.map((profile) => [profile, new Map()]));
const filename = {ranking:'frozen-ranking.yaml', gene:'gene-discovery.yaml', agent:'agent-only.yaml'};
const productPaths = {
  'frozen-ranking.yaml': 'Apollo 入口 examples.bio.frozen_ranking。输入与 Diana 路径相对 YAML。',
  'gene-discovery.yaml': 'Apollo 入口 examples.bio.run_gene_discovery。路径相对 YAML，环境变量由 Hydra 解析。',
  'agent-only.yaml': 'Apollo 入口 examples.bio.run_agent_only。路径相对 YAML。',
  'settings.json': '放到执行时 PI_CODING_AGENT_DIR。同步需要保留的 Pi 原生字段后，由 Pi 自己加载。',
  'models.json': '将 provider 合并到 PI_CODING_AGENT_DIR 中的原生 models.json。租户凭据由环境变量读取。',
};
let profile = 'ranking';
let selected = 'agent';
let file = filename[profile];
let filter = '';

const fieldLabels = {
  'workflow.experiment.model.name':'模型', 'workflow.model':'模型',
  'workflow.experiment.model.reasoning_effort':'推理强度', 'workflow.reasoning_effort':'推理强度',
  'workflow.runtime.agent':'Agent 入口', 'workflow.runtime.session.timeout_s':'会话超时（秒）',
  'workflow.timeout_s':'会话超时（秒）', 'workflow.experiment.task.rounds':'STATE 总轮数',
  [CALLS_PATH]:'STATE 调用上限', [SEEDS_PATH]:'Seed 表',
  [GRADING_BUDGET]:'Recall@Budget 比例', [PROPOSAL_BUDGET]:'提案预算比例',
  [`${GRADING_OPTIONS}.metrics.fdr_target`]:'Recall@FDR 阈值',
  [`${GRADING_OPTIONS}.validation.max_calls`]:'评估调用上限',
  [`${GRADING_OPTIONS}.sandbox.timeout_seconds`]:'评估超时（秒）',
  [`${GRADING_OPTIONS}.sandbox.max_input_bytes`]:'评估输入上限（字节）',
  [`${GRADING_OPTIONS}.sandbox.max_output_bytes`]:'评估输出上限（字节）',
  [`${GRADING_OPTIONS}.sandbox.memory`]:'评估容器内存',
  [`${GRADING_OPTIONS}.sandbox.pids_limit`]:'评估容器进程上限',
  'workflow.experiment.task.proposal_top_k':'提案 top-k',
  'workflow.inputs.cells_per_perturbation':'每候选细胞数',
  'workflow.inference_budget.max_cells_per_candidate':'每候选细胞上限',
  'workflow.inference_budget.total_candidate_cells':'总细胞预算',

  'workflow.retrieval.mode':'检索模式', 'workflow.retrieval.cache_dir':'缓存目录',
  'workflow.retrieval.cache_ttl_s':'缓存有效期（秒）', 'workflow.retrieval.max_attempts':'HTTP 尝试次数',
  'workflow.retrieval.timeout_s':'HTTP 超时（秒）', 'workflow.research_protocol.max_tool_calls_per_inference':'每轮工具次数',
  'pi.compaction.enabled':'自动压缩', 'pi.compaction.reserveTokens':'摘要预留 tokens',
  'pi.compaction.keepRecentTokens':'最近历史保留目标', 'pi.httpIdleTimeoutMs':'HTTP 空闲超时（毫秒）',
  'gateway.id':'Pi provider 名称', 'gateway.config.baseUrl':'vLLM 网关地址',
  'gateway.config.apiKey':'租户密钥环境变量', 'gateway.config.models.0.id':'网关模型 ID',
  'gateway.config.models.0.contextWindow':'上下文窗口', 'gateway.config.models.0.maxTokens':'输出上限',
};

function labelFor(path) {
  if (path === 'enabled.legacy') return '启用旧方案对照';
  if (path.startsWith('enabled.')) return `启用 ${path.split('.')[1]}`;
  if (path.startsWith('included.')) return `纳入 ${path.split('.')[1]}`;
  return path.replace(/^workflow\./, '');
}

function groupFor(path) {
  if (path.startsWith('workflow.splits.')) return path.split('.')[2];
  if (path.startsWith('workflow.retrieval.sources.')) return path.split('.')[3];
  if (path.startsWith('included.')) return path.split('.')[1];
  if (path.includes('.prompts.')) return '提示模板';
  if (path.startsWith('workflow.analysis.')) return '分析绑定';
  if (path.startsWith(`${GRADING_OPTIONS}.metrics.`)) return '评分指标';
  if (path.startsWith(`${GRADING_OPTIONS}.validation.`)) return '评估调用预算';
  if (path.startsWith(`${GRADING_OPTIONS}.sandbox.`)) return '评估沙箱';
  if (path.startsWith('workflow.target_scoring.')) return 'TRAIN 目标映射';
  if (path.startsWith('workflow.research_protocol.')) return '研究记录';
  if (path.startsWith('pi.retry.')) return '网络与自动重试';
  if (path.startsWith('pi.compaction.')) return '上下文压缩';
  if (path.startsWith('gateway.config.models.0.compat.')) return 'OpenAI 兼容选项';
  return null;
}

function candidates(key) {
  const draft = drafts[profile];
  const fields = sectionFields(profile, draft, key).filter(({path}) =>
    filter || $('show-all').checked || fieldIsActive(draft, path));
  if (!filter || sectionsFor(profile)[key].title.toLowerCase().includes(filter)) return fields;
  return fields.filter(({path, hint}) => `${labelFor(path)} ${fieldLabels[path] ?? ''} ${hint ?? ''}`.toLowerCase().includes(filter));
}

function visibleSections() {
  return Object.keys(sectionsFor(profile)).filter((key) => !filter || candidates(key).length);
}

function edit(path, value) {
  pending[profile].delete(path);
  parseErrors[profile].delete(path);
  const linked = applyEdit(profile, drafts[profile], path, value);
  for (const other of linked) {
    pending[profile].delete(other);
    parseErrors[profile].delete(other);
  }
  $('edit-status').textContent = linked.length
    ? `已同步 ${linked.map((key) => fieldLabels[key] ?? labelFor(key)).join('、')}。` : '';
  $('edit-links').replaceChildren(...relatedSettings(profile, drafts[profile], path, linked).map(({note, fields}) => {
    const row = element('div', null, {class:'config-links'});
    row.append(element('p', note));
    for (const key of fields) {
      const button = element('button', fieldLabels[key] ?? labelFor(key), {type:'button', 'data-related':key});
      button.addEventListener('click', () => goToField(key));
      row.append(button);
    }
    return row;
  }));
  return linked;
}

function choose(key, {focus = false, clearFilter = false} = {}) {
  selected = key;
  $('edit-status').textContent = '';
  $('edit-links').replaceChildren();
  if (clearFilter) {
    filter = '';
    $('search').value = '';
  }
  file = key === 'pi' ? 'settings.json' : key === 'gateway' ? 'models.json' : filename[profile];
  render();
  if (focus) {
    $('section-title').focus({preventScroll:true});
    $('section-intro').scrollIntoView({block:'start'});
  }
}

function navButton(key, text, count) {
  const button = element('button', text, {type:'button', 'aria-pressed':String(selected === key)});
  button.append(element('small', String(count)));
  button.addEventListener('click', () => choose(key, {
    focus: window.matchMedia('(max-width:580px)').matches,
  }));
  return button;
}

function renderNav() {
  const keys = visibleSections();
  if (!keys.includes(selected) && keys.length) selected = keys[0];
  const sections = sectionsFor(profile);
  $('sections').replaceChildren(...keys.map((key) => navButton(key, sections[key].title, candidates(key).length)));
  renderFlow(profile, selected, (key) => choose(key, {focus:true, clearFilter:true}));
}

function renderField(field) {
  const { path, type, locked, choices, hint, nullable } = field;
  const draft = drafts[profile];
  const value = read(draft, path);
  const row = element('div', null, {'class':`field${['array','object','textarea'].includes(type) ? ' wide' : ''}`});
  const id = `field-${path.replaceAll('.', '-')}`;
  const label = element('label', null, {for:id});
  if (fieldLabels[path]) label.append(element('span', fieldLabels[path]));
  label.append(element('code', labelFor(path)));
  const message = hint ?? (nullable ? '留空导出 null 或沿用默认值。' : '');
  if (message) label.append(element('small', message, {id:`hint-${id}`}));
  if (!fieldIsActive(draft, path)) label.append(element('small', '所在配置块未启用。当前编辑作为草稿。'));
  row.append(label);
  let input;
  if (choices) {
    input = element('select', null);
    for (const choice of choices) input.append(element('option', choice || 'null', {value:choice}));
    input.value = value ?? '';
  } else if (['array','object','textarea'].includes(type)) {
    input = element('textarea', null, {spellcheck:'false', rows:type === 'textarea' ? '4' : '2'});
    input.value = pending[profile].get(path) ?? (type === 'textarea' ? value : JSON.stringify(value));
  } else {
    input = element('input', null, {type:type === 'boolean' ? 'checkbox' : type === 'number' && !locked ? 'number' : 'text'});
    if (type === 'boolean') input.checked = value;
    else input.value = pending[profile].get(path) ?? value ?? '';
    if (type === 'number') input.step = field.integer ? '1' : 'any';
    if (locked && value === null) input.placeholder = 'null';
  }
  input.id = id;
  input.dataset.path = path;
  input.disabled = Boolean(locked);
  if (message) input.setAttribute('aria-describedby', `hint-${id}`);
  input.addEventListener(['boolean','select'].includes(input.type) || choices ? 'change' : 'input', () => {
    parseErrors[profile].delete(path);
    pending[profile].delete(path);
    let linked = [];
    try {
      let next;
      if (type === 'object' || type === 'array') {
        pending[profile].set(path, input.value);
        next = JSON.parse(input.value);
        if (type === 'object' ? !objectValue(next) : !Array.isArray(next)) throw Error('格式错误');
      } else if (type === 'boolean') next = input.checked;
      else if (nullable && !input.value.trim()) next = null;
      else if (type === 'number') {
        next = input.valueAsNumber;
        if (!Number.isFinite(next)) throw Error('数字无效');
      } else next = input.value;
      linked = edit(path, next);
      if (type === 'object' || type === 'array') pending[profile].set(path, input.value);
    } catch {
      parseErrors[profile].set(path, '输入格式无效。预览保留上一个可解析值。');
      pending[profile].set(path, input.value);
    }
    if (path === 'workflow.runtime.audit.enabled' || path.startsWith('enabled.') || path.startsWith('included.')
        || linked.some((key) => key.startsWith('enabled.'))) {
      const selection = input.tagName === 'TEXTAREA' ? [input.selectionStart, input.selectionEnd] : null;
      render();
      const control = document.getElementById(id);
      if (control) {
        const group = control.closest('details');
        if (group) group.open = true;
        control.focus({preventScroll:true});
        if (selection) control.setSelectionRange(...selection);
      }
    } else {
      for (const other of linked) {
        const control = [...$('fields').querySelectorAll('[data-path]')].find((node) => node.dataset.path === other);
        if (!control) continue;
        const value = read(draft, other);
        if (control.type === 'checkbox') control.checked = value;
        else control.value = value;
      }
      updatePreview();
    }
  });
  row.append(input);
  return row;
}

function appendDetails(container, title, text, attrs = {}) {
  const details = element('details', null, {'class':'field-group', ...attrs});
  details.append(element('summary', title));
  if (text) details.append(element('pre', text));
  container.append(details);
  return details;
}

function renderFields() {
  const component = sectionsFor(profile)[selected];
  const intro = $('section-intro');
  intro.className = 'section-intro';
  const details = flowDetails(profile, selected);
  const facts = element('dl', null, {class:'component-facts'});
  for (const [label, value] of [['输入', component.input], ['输出', component.output], ['触发与行为', details]]) {
    facts.append(element('dt', label), element('dd', value));
  }
  const back = element('a', '返回流程图 ↑', {href:'#pipeline', class:'back-to-flow'});
  back.addEventListener('click', (event) => {
    event.preventDefault();
    $('pipeline').querySelector(`[data-node="${selected}"]`)?.focus();
  });
  const heading = element('div', null, {class:'section-heading'});
  heading.append(element('h2', component.title, {id:'section-title', tabindex:'-1'}), back);
  intro.replaceChildren(heading, facts);
  if (component.source.includes('/')) {
    intro.append(element('code', component.source));
  } else intro.append(element('p', component.source));
  if (['pi','budget','retrieval'].includes(selected)) {
    intro.append(element('p', '', {id:'derived',class:'derived'}));
  }
  const fieldContainer = $('fields');
  fieldContainer.replaceChildren();
  const available = candidates(selected);
  if (!available.length) fieldContainer.append(element('p', '没有匹配字段。', {class:'empty'}));
  const groups = new Map();
  for (const field of available) {
    const key = groupFor(field.path);
    if (key && !groups.has(key)) {
      const id = `${profile}:${selected}:${key}`;
      const shown = Boolean(filter) || (openGroups.get(id) ?? ['上下文压缩', '评分指标'].includes(key));
      const group = appendDetails(fieldContainer, key, null, shown ? {open:''} : {});
      group.addEventListener('toggle', () => { if (!filter) openGroups.set(id, group.open); });
      groups.set(key, group);
    }
    (groups.get(key) ?? fieldContainer).append(renderField(field));
  }
}

function updatePreview() {
  const draft = drafts[profile];
  const derived = $('derived');
  if (derived && selected === 'pi') {
    const compact = draft.pi.compaction;
    const window = draft.gateway.config.models[0].contextWindow;
    derived.textContent = compact.enabled
      ? `客户端自动压缩阈值 ${window.toLocaleString('en-US')} − ${compact.reserveTokens.toLocaleString('en-US')} = ${(window - compact.reserveTokens).toLocaleString('en-US')} tokens。`
      : 'Pi 自动压缩已关闭。';
  }
  if (derived && selected === 'budget') {
    const quota = draft.workflow.inference_budget;
    derived.textContent = `${quota.max_state_calls} 次 STATE 含 scout。调用扣款为候选数 × ${draft.workflow.inputs.cells_per_perturbation}。`;
  }
  if (derived && selected === 'retrieval') {
    const retrieval = draft.workflow.retrieval;
    derived.textContent = !draft.enabled.retrieval ? '本次导出关闭数据库检索。' : retrieval.mode === 'replay'
      ? 'Replay 仅读 SQLite，未命中报错。' : `Live 缓存 TTL ${retrieval.cache_ttl_s} 秒，过期后重新请求。`;
  }
  const files = makeFiles(profile, draft);
  if (!own(files, file)) file = filename[profile];
  const fileButtons = Object.keys(files).map((name) => {
    const button = element('button', name, {type:'button', 'aria-pressed':String(name === file)});
    button.addEventListener('click', () => { file = name; updatePreview(); $('preview').focus(); });
    return button;
  });
  $('files').replaceChildren(...fileButtons);
  $('preview').value = files[file];
  $('file-note').textContent = productPaths[file];
  const issues = validate(profile, draft, parseErrors[profile]);
  updateFlowStatus(profile, draft, issues);
  $('download').textContent = `下载 ${file}`;
  $('download').disabled = $('bundle').disabled = $('copy').disabled = issues.length > 0;
  $('copy-status').textContent = '';
  const invalid = new Set(issues.map(({path}) => path));
  for (const input of $('fields').querySelectorAll('[data-path]')) {
    input.setAttribute('aria-invalid', String(invalid.has(input.dataset.path)));
  }
  renderReview(draft, issues);
}

function goToField(path) {
  if (['workflow.experiment.model.name','workflow.model','workflow.runtime.model'].includes(path)) path = 'gateway.config.models.0.id';
  if (path === PROPOSAL_BUDGET) path = GRADING_BUDGET;
  const key = Object.keys(sectionsFor(profile)).find((name) =>
    sectionFields(profile, drafts[profile], name).some((field) => field.path === path));
  if (!key) return;
  choose(key, {clearFilter:true});
  const target = [...$('fields').querySelectorAll('[data-path]')].find((input) => input.dataset.path === path);
  const details = target?.closest('details');
  if (details) details.open = true;
  target?.focus();
}

function renderReview(draft, issues) {
  const health = $('config-health');
  const changes = changedSettings(profile, draft, baselines[profile]);
  health.dataset.invalid = String(issues.length > 0);
  health.replaceChildren(
    element('strong', issues.length ? `有 ${issues.length} 项配置待处理` : '通过页面校验'),
    element('small', issues.length ? '在变更页点击错误可跳到对应字段。' : '真实路径、镜像和凭据由运行入口检查。'),
  );
  const list = element('div', null, {class:'issue-list'});
  for (const {path, text} of issues) {
    const button = element('button', `${labelFor(path)} · ${text}`, {type:'button'});
    button.addEventListener('click', () => goToField(path));
    list.append(button);
  }
  const suggestions = suggestedEdits(profile, draft, issues).map(({path,value,title,detail}) => {
    const button = element('button', title, {type:'button', title:detail, class:'fix-action'});
    button.addEventListener('click', () => {
      edit(path, value);
      render();
      goToField(path);
      $('edit-status').textContent = '已应用建议，变更记录已更新。';
    });
    return button;
  });
  $('issues').replaceChildren(...(issues.length ? [list, ...suggestions] : []));

  const changesPanel = $('changes');
  changesPanel.replaceChildren(element('p', changes.length ? `相对示例变更 ${changes.length} 项` : '导出值与当前示例一致。', {class:'empty'}));
  if (changes.length) {
    const truncate = (value) => {
      const serialized = JSON.stringify(value);
      return serialized.length > 55 ? `${serialized.slice(0, 52)}…` : serialized;
    };
    const log = element('div', null, {class:'change-log'});
    for (const {path,before,after} of changes) {
      const button = element('button', null, {type:'button', class:'change-item', 'data-change':path});
      button.append(element('span', labelFor(path)), element('code', `${truncate(before)} → ${truncate(after)}`));
      button.addEventListener('click', () => goToField(path));
      log.append(button);
    }
    changesPanel.append(log);
  }
}

function render() {
  renderNav();
  renderFields();
  updatePreview();
}

function showView(view) {
  for (const button of document.querySelectorAll('[data-view]')) {
    const active = button.dataset.view === view;
    button.setAttribute('aria-pressed', String(active));
    $(button.getAttribute('aria-controls')).hidden = !active;
  }
}

function syncPreset() {
  $('preset-box').hidden = profile !== 'gene';
  $('preset-note').textContent = genePresets[$('preset').value].detail;
}

$('preset').replaceChildren(...Object.entries(genePresets).map(([id, preset]) => element('option', preset.title, {value:id})));
$('preset').addEventListener('change', syncPreset);
$('apply-preset').addEventListener('click', () => {
  const preset = genePresets[$('preset').value];
  for (const [path, value] of preset.edits) edit(path, value);
  goToField(preset.edits.at(-1)[0]);
  showView('review');
  $('edit-status').textContent = `已应用「${preset.title}」。`;
});
for (const button of document.querySelectorAll('[data-view]')) {
  button.addEventListener('click', () => showView(button.dataset.view));
}
$('show-all').addEventListener('change', render);
$('search').addEventListener('input', () => { filter = $('search').value.trim().toLowerCase(); render(); });
$('profile').addEventListener('change', () => {
  profile = $('profile').value;
  $('flow-scroll').scrollLeft = 0;
  syncPreset();
  choose('agent', {clearFilter:true});
});
$('reset').addEventListener('click', () => {
  if (!window.confirm('把当前入口的编辑恢复为示例值？')) return;
  drafts[profile] = fresh(profile);
  pending[profile].clear();
  parseErrors[profile].clear();
  choose('agent', {clearFilter:true});
});
function saveBlob(name, blob) {
  const url = URL.createObjectURL(blob);
  const link = element('a', null, {href:url, download:name});
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function configTar(files) {
  const encoder = new TextEncoder();
  const octal = (value, width) => value.toString(8).padStart(width - 1, '0') + '\0';
  const parts = [];
  for (const [name, content] of Object.entries(files)) {
    const data = encoder.encode(content);
    const header = new Uint8Array(512);
    const put = (offset, text) => header.set(encoder.encode(text), offset);
    put(0, name);
    put(100, '0000600\0');
    for (const offset of [108,116]) put(offset, '0000000\0');
    put(124, octal(data.length, 12));
    put(136, octal(0, 12));
    put(148, '        ');
    put(156, '0');
    put(257, 'ustar\0' + '00');
    put(148, octal(header.reduce((sum, byte) => sum + byte, 0), 7) + ' ');
    parts.push(header, data, new Uint8Array((512 - data.length % 512) % 512));
  }
  return new Blob([...parts, new Uint8Array(1024)], {type:'application/x-tar'});
}

$('download').addEventListener('click', () => {
  saveBlob(file, new Blob([$('preview').value], {type:'text/plain;charset=utf-8'}));
});
$('bundle').addEventListener('click', () => {
  const files = Object.fromEntries(Object.entries(makeFiles(profile, drafts[profile])).map(([name, value]) =>
    [name.endsWith('.json') ? `pi/${name}` : name, value]));
  const entry = {ranking:'frozen_ranking', gene:'run_gene_discovery', agent:'run_agent_only'}[profile];
  files['README.txt'] = `Apollo Bio configuration\n\nWorkflow: ${filename[profile]}\n`
    + `Validate on the target host: python -m examples.bio.${entry} --config ${filename[profile]} --validate-config\n`
    + 'Merge the provider in pi/models.json and the values in pi/settings.json into the effective PI_CODING_AGENT_DIR.\n'
    + 'Supply the referenced key environment variable. Check the target host gateway and /v1/models before launching.\n';
  saveBlob(`bio-${profile}-config.tar`, configTar(files));
});
$('copy').addEventListener('click', async () => {
  const preview = $('preview');
  try { await navigator.clipboard.writeText(preview.value); }
  catch {
    preview.select();
    if (!document.execCommand('copy')) {
      $('copy-status').textContent = '内容已选中，可按复制快捷键。';
      return;
    }
  }
  $('copy-status').textContent = '已复制。';
});
syncPreset();
render();
