const geneFlow = {
  lanes: [
    ['Task and model', [
      ['inputs', 'Dataset and STATE scout'], ['task', 'Candidates and AgentTask'],
      ['agent', 'Headless Pi'], ['gateway', 'Chat Completions gateway'],
    ]],
    ['Round execution', [
      ['budget', 'STATE calls and seeds'], ['retrieval', 'Database and SQLite'],
      ['tools', 'Bio MCP and analysis'], ['pi', 'Messages · compact'],
    ]],
    ['Artifacts and scoring', [
      ['workspace', 'Session files and artifacts'], ['evidence', 'Evidence and isolated scoring'],
      ['output', 'Resolved config and results'], ['audit', 'Local traces and Diana export'],
    ]],
  ],
  edges: [
    {from:'inputs', to:'task', label:'Candidates'},
    {from:'task', to:'agent', label:'Prompt'},
    {from:'agent', to:'gateway', label:'HTTP', both:true},
    {from:'budget', to:'inputs', label:'Budget'},
    {from:'tools', to:'agent', label:'MCP', both:true, toPort:.30},
    {from:'tools', to:'retrieval', label:'Query', both:true},
    {from:'pi', to:'agent', label:'Context', toPort:.75},
    {from:'tools', to:'workspace', label:'Tool artifacts', fromPort:.27, toPort:.72},
    {from:'workspace', to:'evidence', label:'References'},
    {from:'evidence', to:'output', label:'Scores'},
    {from:'output', to:'audit', label:'On completion', optional:true},
    {from:'pi', to:'audit', label:'Session audit', optional:true},
  ],
  details: {
    inputs: 'Validate the dataset and STATE bindings, then freeze the candidate set. The scout uses the first STATE allocation and provides initial effects and matrix references.',
    task: 'Load the task, candidates, and prompts at startup. Create an AgentTask for each ranking proposal.',
    agent: 'Start Pi for each AgentTask. Pi calls the selected Bio MCP tool and includes the result in later model requests.',
    gateway: 'Pi uses the provider in models.json and resolves credentials from the environment.',
    budget: 'Reserve budget before the scout and each STATE call. Record the candidate count times cells per candidate in inference-budget.json.',
    retrieval: 'bio_database_retrieve reads SQLite. Live mode refreshes expired responses. Replay uses saved responses.',
    tools: 'Pi registers the granted Bio MCP tools. Matrix analysis requires an analysis binding. artifact_get reads artifacts covered by the tool grant.',
    pi: 'Pi compacts history against the model context window and sends the summary with retained recent messages. With auditing enabled, the tool output is captured separately.',
    workspace: 'Pi uses a session directory under agent-workspaces/ and removes it after completion. The run retains tool-artifacts/ for authorized MCP reads.',
    evidence: 'The isolated Diana evaluator grades the final ranking after the configured STATE rounds. TRAIN target mapping is configured separately.',
    output: 'Write resolved-config.yaml at startup, then demo_run.json and the final scores. Adaptive Gene Discovery uses memory.mode off.',
    audit: 'When enabled, save Pi requests, tool responses, and compaction events. Set a results directory to export evidence for Diana Research.',
  },
};

const agentFlow = {
  lanes: [
    ['Task and model', [
      ['task', 'Public candidates and AgentTask'], ['agent', 'Headless Pi'], ['gateway', 'Chat Completions gateway'],
    ]],
    ['Execution and results', [
      ['tools', 'Optional Bio MCP'], ['pi', 'Messages · compact'], ['output', 'solution.json'],
    ]],
  ],
  edges: [
    {from:'task', to:'agent', label:'Prompt'},
    {from:'agent', to:'gateway', label:'HTTP', both:true},
    {from:'tools', to:'agent', label:'MCP', both:true, toPort:.19},
    {from:'pi', to:'agent', label:'Context', toPort:.62},
    {from:'agent', to:'output', label:'Proposal', fromPort:.88, toPort:.80},
  ],
  details: {
    task: 'Build an AgentTask from candidates, public evidence, and prompts. Validate the final JSON proposal.',
    agent: 'Generate a proposal in one Pi session. AgentTask supplies the prompts. Pi loads the model and network settings.',
    gateway: geneFlow.details.gateway,
    tools: 'If configured, Bio MCP exposes granted tools and returns their results to the Pi session.',
    pi: 'Pi bases compaction on the history and the model context window. settings.json controls the compaction reserve, retained history, and retries.',
    output: 'Validate the proposal and write solution.json and resolved-config.yaml.',
  },
};

const rankingFlow = {
  lanes: [
    ['Task and execution', [
      ['inputs', 'STATE and database snapshot'], ['task', '150 K562 tasks'],
      ['agent', `Pi ${catalog.ranking.runtime.pi_version}`], ['gateway', 'Chat Completions gateway'],
    ]],
    ['Prediction seal and scoring', [
      ['splits', 'Split mappers and weights'], ['evidence', 'Diana recall'], ['output', 'Scores and Pi traces'],
    ]],
    ['Session settings', [['pi', 'Messages · compact']]],
  ],
  edges: [
    {from:'inputs', to:'splits', label:'Features'},
    {from:'task', to:'agent', label:'Tasks'},
    {from:'agent', to:'gateway', label:'HTTP', both:true},
    {from:'pi', to:'agent', label:'Context'},
    {from:'agent', to:'splits', label:'Finalize'},
    {from:'splits', to:'evidence', label:'Sealed rankings'},
    {from:'evidence', to:'output', label:'Per task'},
  ],
  details: {
    inputs: 'Verify the feature bank against the TRAIN manifest. Each split shares STATE evidence across its 50 tasks and loads database features when its weight is positive.',
    task: 'Build 50 tasks per split from the official candidate index. Each task has 502 candidates. The grader reads the TEST labels.',
    agent: 'Pi queries the enabled sources and finalizes. The tools return coverage and evidence references. Apollo computes the ranking.',
    gateway: geneFlow.details.gateway,
    pi: 'Compaction starts disabled for this profile. Configure it in Pi settings.json.',
    splits: 'Use split-specific TRAIN mappers for STATE and optional database features. Apply the database adjustment to candidates with STATE evidence.',
    evidence: 'Run grading after sealing the complete predictions. Grading loads the TEST labels and computes both recall metrics with Diana.',
    output: 'Export per-task scores and optional Pi traces to the configured Diana Research results directory.',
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
    ? 'Select a node to edit its settings. Dashed lines show optional audit links.'
    : 'Select a node to edit its settings.';
}

let flowResizeObserver;

function updateFlowStatus(profile, draft, issues) {
  const enabled = new Map([['pi', draft.pi.compaction.enabled]]);
  if (profile === 'gene') {
    enabled.set('retrieval', draft.enabled.retrieval);
    enabled.set('audit', draft.workflow.runtime.audit.enabled);
  }
  const issuePaths = new Set(issues.map(({path}) => path));
  for (const node of $('pipeline').querySelectorAll('[data-node]')) {
    const key = node.dataset.node;
    const issueCount = sectionFields(profile, draft, key).filter(({path}) => issuePaths.has(path)).length;
    const status = node.querySelector('.flow-status');
    node.dataset.invalid = String(issueCount > 0);
    const disabled = enabled.get(key) === false;
    status.hidden = !disabled && !issueCount;
    status.textContent = issueCount ? `${issueCount} issues`
      : key === 'pi' ? 'Compaction disabled' : 'Inactive';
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
