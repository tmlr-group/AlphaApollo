const geneFlow = {
  lanes: [
    ['任务与模型', [
      ['inputs', '数据集 · STATE scout'], ['task', '候选 · AgentTask'],
      ['agent', 'Headless Pi'], ['gateway', 'Qwen · Chat Completions'],
    ]],
    ['回合内执行', [
      ['budget', 'STATE 调用 · seed'], ['retrieval', '数据库 · SQLite'],
      ['tools', 'Bio MCP · 分析'], ['pi', 'Messages · compact'],
    ]],
    ['产物与观测', [
      ['workspace', '会话目录 · ArtifactRef'], ['evidence', '预算证据 · 隔离评分'],
      ['output', '配置快照 · 最终结果'], ['audit', 'Diana → Langfuse'],
    ]],
  ],
  edges: [
    {from:'inputs', to:'task', label:'候选'},
    {from:'task', to:'agent', label:'提示'},
    {from:'agent', to:'gateway', label:'HTTP', both:true},
    {from:'budget', to:'inputs', label:'额度'},
    {from:'tools', to:'agent', label:'MCP', both:true, toPort:.30},
    {from:'tools', to:'retrieval', label:'查询', both:true},
    {from:'pi', to:'agent', label:'上下文', toPort:.75},
    {from:'tools', to:'workspace', label:'工具产物', fromPort:.27, toPort:.72},
    {from:'workspace', to:'evidence', label:'引用'},
    {from:'evidence', to:'output', label:'评分'},
    {from:'output', to:'audit', label:'完成后', optional:true},
    {from:'pi', to:'audit', label:'会话审计', optional:true},
  ],
  details: {
    inputs: '校验数据集与 STATE 绑定后冻结候选。Scout 消耗第一笔 STATE 额度，并提供初始效果与矩阵引用。',
    task: '启动时解析任务、候选和提示模板。每次提出新排名时构造 AgentTask。',
    agent: '收到 AgentTask 后启动 Pi。模型选择工具后，Pi 调用 Bio MCP，并把结果放进后续模型请求。',
    gateway: 'Pi 发起 Chat Completions 时使用 models.json 中的 provider。租户凭据在运行时通过环境变量解析。',
    budget: 'Scout 和后续 STATE 调用都预留预算，扣款单位为候选数 × 每候选细胞数。账本写入 inference-budget.json。',
    retrieval: '模型调用 bio_database_retrieve 时读取 SQLite。Live 按 TTL 刷新缓存，Replay 使用已有记录。',
    tools: 'Pi 只注册本次获准的 Bio MCP 工具。选择矩阵分析工具时需要 analysis 绑定。产物用 artifact_get 按授权引用读取。',
    pi: 'Pi 根据实际会话历史和模型窗口触发 compact。摘要和保留的近期消息进入后续请求。长工具原文可在启用审计后检视。',
    workspace: '每个 Pi 会话在 agent-workspaces/ 下创建临时目录，完成后清理。tool-artifacts/ 持久保存在 run 目录中，模型通过授权的 MCP 工具读取。',
    evidence: '完成规定的 STATE 轮次后，Diana 的隔离 evaluator 批量评分。指标用于终局排名，TRAIN 目标映射独立配置。',
    output: '启动时写入 resolved-config.yaml。结束时写入 demo_run.json 和评分结果。Adaptive Gene Discovery 的 memory.mode 固定为 off。',
    audit: '启用后保留 Pi 请求、工具结果与 compact 事件。导出目录对接 Diana Research。Langfuse 项目和凭据由 Diana 服务端管理。',
  },
};

const agentFlow = {
  lanes: [
    ['任务与模型', [
      ['task', '公开候选 · AgentTask'], ['agent', 'Headless Pi'], ['gateway', 'Qwen · Chat Completions'],
    ]],
    ['运行与结果', [
      ['tools', '可选 Bio MCP'], ['pi', 'Messages · compact'], ['output', 'solution.json'],
    ]],
  ],
  edges: [
    {from:'task', to:'agent', label:'提示'},
    {from:'agent', to:'gateway', label:'HTTP', both:true},
    {from:'tools', to:'agent', label:'MCP', both:true, toPort:.19},
    {from:'pi', to:'agent', label:'上下文', toPort:.62},
    {from:'agent', to:'output', label:'提案', fromPort:.88, toPort:.80},
  ],
  details: {
    task: '用候选、公开证据和提示模板构造 AgentTask，并约束最后的 JSON 提案格式。',
    agent: '一次连续的 Pi 会话生成提案。AgentTask 提供系统与用户提示，模型与网络设置由 Pi 加载。',
    gateway: geneFlow.details.gateway,
    tools: '配置工具时由 Bio MCP 公开获准的工具 schema。模型触发工具调用后，结果返回当前 Pi 会话。',
    pi: 'Pi 根据当前历史和模型窗口执行自动压缩。settings.json 控制摘要预留、保留历史和网络重试。',
    output: '校验提案后，写入 solution.json 和 resolved-config.yaml。',
  },
};

const rankingFlow = {
  lanes: [
    ['任务与执行', [
      ['inputs', 'STATE · 数据库快照'], ['task', '150 题 · K562'], ['agent', 'Pi 1.5.0'], ['gateway', 'Qwen · medium'],
    ]],
    ['封存与评分', [
      ['splits', 'split mapper · 数据库权重'], ['legacy', '旧方案封存预测'], ['evidence', 'Diana · 两项 Recall'], ['output', '评分 · Pi 轨迹'],
    ]],
    ['会话设置', [['pi', 'Messages · compact']]],
  ],
  edges: [
    {from:'inputs', to:'splits', label:'特征'},
    {from:'task', to:'agent', label:'题目'},
    {from:'agent', to:'gateway', label:'HTTP', both:true},
    {from:'pi', to:'agent', label:'上下文'},
    {from:'agent', to:'splits', label:'提交'},
    {from:'splits', to:'evidence', label:'封存排名'},
    {from:'legacy', to:'evidence', label:'对照'},
    {from:'evidence', to:'output', label:'逐题'},
  ],
  details: {
    inputs: '启动时验证特征 bank 和 TRAIN 清单的 SHA-256。只读取 STATE 和权重大于零时的数据库特征。每个 split 的 50 题共享证据。',
    task: '从各 split 的官方候选索引生成任务。每题有 502 个候选。测试标签交给评分阶段。',
    agent: 'Pi 调用启用来源并提交。工具返回覆盖数与证据文件引用，完整数值留在工作区。Apollo 负责计算排名。',
    gateway: geneFlow.details.gateway,
    pi: '启动设置默认关闭自动压缩。工具回复只有简短回执，可以按会话需要调整 Pi settings.json。',
    splits: '用各自的 TRAIN-only mapper 映射 STATE 及可选数据库特征。数据库只能为有 STATE 证据的候选补分。',
    legacy: '启用后为三个 split 各绑定一份封存对照。按候选 ID 和 Hallmark 对齐后，与本轮方案用同一 Diana 协议复算。',
    evidence: '完整预测封存后才读取标签。加载绑定的 Diana scorer，保存每个方法的两项 Recall。',
    output: '导出每题指标及 Apollo 的 Pi provider 轨迹。Diana Research 可读取该目录。',
  },
};

function flowFor(profile) {
  return {gene:geneFlow, agent:agentFlow, ranking:rankingFlow}[profile];
}

function flowDetails(profile, key) {
  return flowFor(profile).details[key];
}

function renderFlow(profile, selected, choose) {
  const {lanes, edges} = flowFor(profile);
  const stage = $('pipeline');
  stage.style.setProperty('--flow-columns', lanes[0][1].length);
  const lines = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
  lines.setAttribute('class', 'flow-edges');
  lines.setAttribute('aria-hidden', 'true');
  const sections = sectionsFor(profile);
  const nodes = new Map();
  stage.replaceChildren(lines, ...lanes.map(([title, entries]) => {
    const lane = element('section', null, {class:'flow-lane', 'aria-label':title});
    lane.append(element('h2', title));
    for (const [key, caption] of entries) {
      const button = element('button', null, {
        type:'button', class:'flow-node', 'data-node':key, 'aria-pressed':String(selected === key),
        'aria-controls':'component-settings',
      });
      button.append(element('strong', sections[key].title), element('small', caption),
        element('span', '', {class:'flow-status', hidden:''}));
      button.addEventListener('click', () => choose(key));
      nodes.set(key, button);
      lane.append(button);
    }
    return lane;
  }));
  const draw = () => drawFlowEdges(stage, lines, nodes, edges, selected);
  flowResizeObserver?.disconnect();
  flowResizeObserver = new ResizeObserver(draw);
  flowResizeObserver.observe(stage);
  draw();
  $('profile-note').textContent = profile === 'gene'
    ? '点击节点查看详情并编辑配置。虚线表示可选审计链路。'
    : '点击节点查看详情并编辑配置。';
}

let flowResizeObserver;

function updateFlowStatus(profile, draft, issues) {
  const enabled = new Map([['pi', draft.pi.compaction.enabled]]);
  if (profile === 'gene') {
    enabled.set('retrieval', draft.enabled.retrieval);
    enabled.set('audit', draft.workflow.runtime.audit.enabled);
  }
  if (profile === 'ranking') enabled.set('legacy', draft.enabled.legacy);
  const issuePaths = new Set(issues.map(({path}) => path));
  for (const node of $('pipeline').querySelectorAll('[data-node]')) {
    const key = node.dataset.node;
    const issueCount = sectionFields(profile, draft, key).filter(({path}) => issuePaths.has(path)).length;
    const status = node.querySelector('.flow-status');
    node.dataset.invalid = String(issueCount > 0);
    const disabled = enabled.get(key) === false;
    status.hidden = !disabled && !issueCount;
    status.textContent = issueCount ? `待处理 ${issueCount} 项`
      : key === 'pi' ? '自动压缩关闭' : '未启用';
  }
}

function drawFlowEdges(stage, lines, nodes, edges, selected) {
  const svg = (tag, attributes) => {
    const value = document.createElementNS(lines.namespaceURI, tag);
    for (const [key, item] of Object.entries(attributes)) value.setAttribute(key, item);
    return value;
  };
  const stageBox = stage.getBoundingClientRect();
  const box = (key) => {
    const rect = nodes.get(key).getBoundingClientRect();
    return {x:rect.x - stageBox.x, y:rect.y - stageBox.y, w:rect.width, h:rect.height};
  };
  lines.setAttribute('viewBox', `0 0 ${stageBox.width} ${stageBox.height}`);
  const defs = svg('defs', {});
  for (const variant of ['base', 'active']) {
    const marker = svg('marker', {
      id:`flow-tip-${variant}`, viewBox:'0 0 8 8', markerWidth:7, markerHeight:7,
      refX:7, refY:4, orient:'auto-start-reverse',
    });
    marker.append(svg('path', {d:'M 0 0 L 8 4 L 0 8 z', class:`flow-tip-${variant}`}));
    defs.append(marker);
  }
  lines.replaceChildren(defs);
  for (const edge of edges) {
    const a = box(edge.from), b = box(edge.to);
    let d, labelX, labelY;
    if (a.y === b.y) {
      const right = a.x < b.x;
      const x1 = right ? a.x + a.w + 2 : a.x - 2;
      const x2 = right ? b.x - 2 : b.x + b.w + 2;
      const y = a.y + a.h / 2;
      d = `M ${x1} ${y} H ${x2}`;
      labelX = (x1 + x2) / 2;
      labelY = y - 6;
    } else {
      const down = a.y < b.y;
      const x1 = a.x + a.w * (edge.fromPort ?? .5);
      const x2 = b.x + b.w * (edge.toPort ?? .5);
      const y1 = down ? a.y + a.h + 2 : a.y - 2;
      const y2 = down ? b.y - 2 : b.y + b.h + 2;
      const mid = (y1 + y2) / 2;
      d = `M ${x1} ${y1} V ${mid} H ${x2} V ${y2}`;
      labelX = Math.abs(x1 - x2) > 15 ? (x1 + x2) / 2 : x1 + 22;
      labelY = mid - 4;
    }
    const active = edge.from === selected || edge.to === selected;
    const arrow = `url(#flow-tip-${active ? 'active' : 'base'})`;
    const group = svg('g', {class:`flow-edge${active ? ' active' : ''}${edge.optional ? ' optional' : ''}`});
    const path = svg('path', {d, 'marker-end':arrow});
    if (edge.both) path.setAttribute('marker-start', arrow);
    const label = svg('text', {x:labelX, y:labelY, 'text-anchor':'middle'});
    label.textContent = edge.label;
    group.append(path, label);
    lines.append(group);
  }
}
