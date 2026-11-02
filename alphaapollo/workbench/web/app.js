const $ = (id) => document.getElementById(id);
const active = new Set(["accepted", "running", "stop_requested", "stopping"]);
let bootstrap,
  inventory = [],
  selected = location.hash === "#workspace" ? "" : location.hash.slice(1),
  current = null;
let timer,
  failures = 0,
  signature = "",
  refreshing = false,
  submitting = false;
let conversationId = localStorage.getItem("alpha-conversation") || "";
let conversation = null;
let conversationSignature = "";
let contextDirty = false;
let contextSignature = "";
let contextRevision = 0;
let navigationRevision = 0;
const draftKey = (id) => `alpha-draft:${id || "independent"}`;
function saveDraft() {
  localStorage.setItem(draftKey(conversationId), $("prompt").value);
}
function inputMode() {
  if (!conversationId) $("input-mode").value = "new";
  else if ($("input-mode").value === "new") $("input-mode").value = "followup";
  set("composer-title", conversationId ? "Conversation input" : "Start a task");
  set(
    "input-mode-note",
    conversationId
      ? "Input belongs to the selected conversation. Queue it, then explicitly Apply after the worker settles. Drafts are saved in this browser."
      : "A new task is independent. Closing this page leaves accepted work running.",
  );
  $("submit").textContent = conversationId ? "Queue input" : "Run task ↗";
  $("profile").disabled = Boolean(conversationId);
}
function selectConversation(id) {
  navigationRevision++;
  artifactRequest++;
  saveDraft();
  localStorage.setItem(
    `alpha-note-draft:${conversationId}`,
    $("memory-content").value,
  );
  conversationId = id;
  $("memory-content").value =
    localStorage.getItem(`alpha-note-draft:${id}`) || "";
  localStorage.setItem("alpha-conversation", id);
  conversation = null;
  conversationSignature = "";
  contextSignature = "";
  contextDirty = false;
  contextRevision++;
  $("input-mode").value = id ? "followup" : "new";
  $("prompt").value = localStorage.getItem(draftKey(id)) || "";
  selected = "";
  current = null;
  location.hash = "";
  show("task-view", false);
  show("artifact-panel", false);
  show("conversation-panel", Boolean(id));
  inputMode();
}
const json = (value) => JSON.stringify(value, null, 2);
const show = (id, visible) => {
  $(id).hidden = !visible;
};
const set = (id, value) => {
  const text = String(value ?? "Unavailable");
  if ($(id).textContent !== text) $(id).textContent = text;
};

// A deliberately small Markdown subset. All source text stays inert, including
// HTML, image syntax and URLs; no model-supplied markup becomes executable DOM.
function renderAnswer(text, completed) {
  const target = $("answer");
  const key = json([text, completed]);
  if (target.dataset.content === key) return;
  target.dataset.content = key;
  if (!completed) {
    target.textContent = text;
    return;
  }
  const blocks = text.split(/(```[^\n]*\n[\s\S]*?(?:```|$))/g);
  target.replaceChildren(
    ...blocks.filter(Boolean).map((block) => {
      const code = /^```[^\n]*\n/.test(block);
      const element = document.createElement(code ? "pre" : "div");
      if (code) {
        const content = document.createElement("code");
        content.textContent = block
          .replace(/^```[^\n]*\n/, "")
          .replace(/```$/, "");
        element.append(content);
      } else {
        for (const line of block.split("\n")) {
          const heading = line.match(/^#{1,3} (.*)$/);
          const row = document.createElement(heading ? "h4" : "div");
          const parts = (heading ? heading[1] : line).split(
            /((?<!`)`[^`]+`(?!`)|\*\*[^*]+\*\*)/g,
          );
          for (const part of parts) {
            const codeSpan = /^`[^`]+`$/.test(part);
            const strongSpan = /^\*\*[^*]+\*\*$/.test(part);
            const inline = document.createElement(
              codeSpan ? "code" : strongSpan ? "strong" : "span",
            );
            inline.textContent = codeSpan
              ? part.slice(1, -1)
              : strongSpan
                ? part.slice(2, -2)
                : part;
            row.append(inline);
          }
          if (!line) row.append(document.createElement("br"));
          element.append(row);
        }
      }
      return element;
    }),
  );
}

let historySignature = "";

async function api(path, body) {
  const response = await fetch(`/api/v1/${path}`, {
    method: body ? "POST" : "GET",
    credentials: "same-origin",
    headers: body
      ? { "Content-Type": "application/json", "X-Alpha-Request": "1" }
      : {},
    body: body ? JSON.stringify(body) : undefined,
    signal: AbortSignal.timeout(8000),
  });
  const data = await response.json();
  if (!response.ok) {
    if (data.error?.code === "session_required")
      await fetch("/", { credentials: "same-origin" });
    throw new Error(
      data.error?.message ?? `Request failed (${response.status}).`,
    );
  }
  if (data.api_version !== 1)
    throw new Error("Unsupported API version. Reload the workbench.");
  return data;
}

function options(element, items, label, selectedValue) {
  const key = json(items.map((item) => [item.id, label(item)]));
  if (element.dataset.options !== key) {
    element.dataset.options = key;
    element.replaceChildren(
      ...items.map((item) => {
        const option = document.createElement("option");
        option.value = item.id;
        option.textContent = label(item);
        return option;
      }),
    );
  }
  if (items.some((item) => item.id === selectedValue))
    element.value = selectedValue;
}

function selectProfiles() {
  const profiles = bootstrap.profiles.filter(
    (p) => p.project_id === $("project").value,
  );
  options($("profile"), profiles, (p) => p.name, $("profile").value);
  const profile = profiles.find((p) => p.id === $("profile").value);
  set(
    "profile-caption",
    profile
      ? `${profile.settings.sampling.max_tokens} output tokens · ${profile.settings.max_turns} turn · concurrency ${profile.settings.client.max_concurrency} · ${profile.device_observation?.device ? `${profile.device_observation.device} (startup-log observation)` : "device unavailable"}`
      : "No runnable profile is configured for this project.",
  );
  $("submit").disabled = submitting || !profile;
}

function renderHistory() {
  const tasks = inventory.filter((t) => t.project_id === $("project").value);
  set("history-count", tasks.length);
  show("history-empty", !tasks.length);
  const next = json(
    tasks.map((task) => [
      task.id,
      task.title,
      task.status,
      task.id === selected,
    ]),
  );
  if (next !== historySignature) {
    historySignature = next;
    const focusedId = document.activeElement?.dataset.historyId;
    $("history").replaceChildren(
      ...tasks.map((task) => {
        const button = document.createElement("button");
        button.className = `history-item${task.id === selected ? " selected" : ""}`;
        button.dataset.historyId = task.id;
        button.setAttribute(
          "aria-current",
          task.id === selected ? "true" : "false",
        );
        button.textContent = task.title || task.id;
        const status = document.createElement("small");
        status.textContent = task.status;
        button.append(status);
        button.addEventListener("click", () => {
          if (!conversation?.tasks.some((t) => t.id === task.id)) {
            const owner = task.ancestry?.conversation_id || "";
            if (owner !== conversationId) selectConversation(owner);
          }
          choose(task.id);
        });
        return button;
      }),
    );
    if (focusedId)
      [...$("history").children]
        .find((button) => button.dataset.historyId === focusedId)
        ?.focus({ preventScroll: true });
  }
  options(
    $("compare-select"),
    tasks.filter((t) => t.status === "completed" && t.id !== selected),
    (t) => t.title,
    $("compare-select").value,
  );
  $("compare-button").disabled =
    !$("compare-select").value || current?.status !== "completed";
}

function readingAnchor() {
  const viewport = $("output-scroll");
  if (viewport.scrollHeight - viewport.scrollTop - viewport.clientHeight < 40)
    return null;
  const rect = viewport.getBoundingClientRect();
  const element = [...$("live-activity").children].find(
    (child) =>
      child.getBoundingClientRect().bottom > rect.top &&
      child.getBoundingClientRect().top < rect.bottom,
  );
  return element ? { element, top: element.getBoundingClientRect().top } : null;
}
function restoreAnchor(anchor) {
  if (anchor?.element.isConnected)
    $("output-scroll").scrollTop +=
      anchor.element.getBoundingClientRect().top - anchor.top;
}

function renderTask(task) {
  if (!freshTask(task)) return;
  const anchor = current?.id === task.id ? readingAnchor() : null;
  if (current?.id !== task.id) set("control-error", "");
  current = task;
  set(
    "elapsed",
    task.elapsed_s == null
      ? "Wall time unavailable"
      : `${task.elapsed_s.toFixed(1)}s task wall time`,
  );
  show("task-view", true);
  show("empty-workspace", false);
  set("task-title", task.title);
  set("task-id", task.id);
  set("task-status", task.status);
  $("task-status").dataset.state = task.status;
  show("stop-task", !task.historical && active.has(task.status));
  $("stop-task").disabled = !["accepted", "running"].includes(task.status);
  $("stop-task").textContent =
    task.status === "stop_requested" || task.status === "stopping"
      ? "Stopping client…"
      : "Stop task";
  const evidence = task.evidence;
  const first = evidence.outputs[0];
  set(
    "task-input",
    task.prompt ||
      first?.input ||
      "Input was not recorded in the display projection.",
  );
  renderAnswer(
    evidence.outputs
      .map((o) => o.text)
      .filter(Boolean)
      .join("\n\n") ||
      (active.has(task.status)
        ? "Waiting for the model response…"
        : "No usable answer recorded."),
    !active.has(task.status),
  );
  set(
    "generation-note",
    active.has(task.status)
      ? "Generation is in progress. Partial output is not a final answer."
      : "Recorded output from Apollo. Successful execution does not establish answer correctness.",
  );
  set(
    "task-notice",
    task.failure?.message ||
      (!active.has(task.status)
        ? evidence.notices.join(" ") ||
          (evidence.trajectory.some(
            (turn) => turn.output_truncated || turn.finish_reason === "length",
          )
            ? "The output reached its token budget and is truncated. Execution completed; the answer may be incomplete."
            : "")
        : ""),
  );
  $("timeline").replaceChildren(
    ...(task.events?.length
      ? task.events
      : [{ state: task.status, at: null }]
    ).map((event) => {
      const li = document.createElement("li");
      li.textContent = `${event.state}${event.at ? ` · ${new Date(event.at).toLocaleTimeString()}` : " · imported evidence"}`;
      return li;
    }),
  );
  $("trajectory").replaceChildren(
    ...evidence.trajectory.map((turn) => {
      const pre = document.createElement("pre");
      pre.textContent = `Turn ${turn.turn} · ${turn.finish_reason || "finish reason unavailable"}\n${turn.output || ""}\n${turn.tools.length ? json(turn.tools) : "No tool calls recorded."}`;
      return pre;
    }),
  );
  if (!evidence.trajectory.length)
    $("trajectory").textContent = "No completed trajectory available yet.";
  let usage = evidence.usage;
  const known = (task.progress?.requests || []).filter((r) => r.usage);
  if (!usage && known.length) {
    usage = {};
    for (const key of ["prompt_tokens", "completion_tokens", "total_tokens"]) {
      const counts = known
        .map((r) => r.usage[key])
        .filter((v) => typeof v === "number");
      if (counts.length) usage[key] = counts.reduce((a, b) => a + b, 0);
    }
  }
  set(
    "usage-note",
    !evidence.usage && known.length
      ? "Partial known usage from completed responses. Interrupted or missing counts remain unknown."
      : "Unavailable counts stay unknown. Request latency is not time to first token.",
  );
  $("usage").replaceChildren(
    ...["prompt_tokens", "completion_tokens", "total_tokens"].map((key) => {
      const row = document.createElement("div");
      row.className = "usage-row";
      const name = document.createElement("span");
      name.textContent = key.replaceAll("_", " ");
      const value = document.createElement("strong");
      value.textContent = usage?.[key] ?? "Unavailable";
      row.append(name, value);
      return row;
    }),
  );
  set("configuration", json(evidence.settings));
  set("identity", json(evidence.identity));
  $("artifacts").replaceChildren(
    ...task.artifacts.map((id) => {
      const button = document.createElement("button");
      button.textContent = `↗ ${id}`;
      button.addEventListener("click", () => openArtifact(task.id, id));
      return button;
    }),
  );
  set("comparison", "");
  renderHistory();
  renderProgress(task);
  renderOperations(task);
  renderRecovery(task);
  restoreAnchor(anchor);
}

function renderRecovery(task) {
  set(
    "recovery-note",
    task.recovery?.reason || "Historical evidence; continuation unavailable.",
  );
  const ancestry = task.ancestry;
  $("attempt-ancestry").replaceChildren();
  if (ancestry?.parent_id) {
    const link = document.createElement("a");
    link.href = `#${ancestry.parent_id}`;
    link.textContent = `${ancestry.kind === "resume" ? "Continued from" : ancestry.kind === "conversation" ? "Conversation follows task" : "New attempt of"} ${ancestry.parent_id}`;
    $("attempt-ancestry").append(link);
  } else if (ancestry?.kind === "conversation") {
    set("attempt-ancestry", "First task in this conversation.");
  }
  const profile = bootstrap?.profiles.find(
    (p) => p.id === task.profile_id && p.project_id === task.project_id,
  );
  show(
    "pause-read",
    task.status === "running" &&
      !ancestry &&
      profile?.settings.profile.mode === "read_only_tools",
  );
  show("resume-task", !!task.recovery?.available);
  show("restart-task", !!task.recovery?.new_attempt);
}

for (const [button, action] of [
  ["pause-read", "pause-read"],
  ["resume-task", "resume"],
  ["restart-task", "restart"],
]) {
  $(button).addEventListener("click", async () => {
    const task = current;
    const originFocus = document.activeElement;
    $(button).disabled = true;
    const key = `alpha-${action}-${task.id}`;
    const identity = sessionStorage.getItem(key) || crypto.randomUUID();
    sessionStorage.setItem(key, identity);
    const body = action === "pause-read" ? {} : { idempotency_key: identity };
    if (action === "resume")
      body.checkpoint_sha256 = task.recovery.checkpoint_sha256;
    try {
      const response = await api(
        `tasks/${encodeURIComponent(task.id)}/${action}`,
        body,
      );
      if (selected === task.id) {
        set("control-error", "");
        choose(response.task.id);
        renderTask(response.task);
        if (
          document.activeElement === originFocus ||
          document.activeElement === document.body
        )
          $("task-title").focus();
      }
    } catch (error) {
      if (selected === task.id) set("control-error", error.message);
    } finally {
      $(button).disabled = false;
    }
  });
}

function freshTask(task) {
  return (
    current?.id !== task.id ||
    (task.events?.at(-1)?.seq || 0) >= (current.events?.at(-1)?.seq || 0)
  );
}
let operationSignature = "";
const decisionsInFlight = new Set();
function renderOperations(task) {
  const next =
    task.id +
    task.status +
    json(task.operations || []) +
    json([...decisionsInFlight]);
  if (next === operationSignature) return;
  operationSignature = next;
  const focused = $("operations").contains(document.activeElement);
  $("operations").replaceChildren(
    ...(task.operations || []).map((operation) => {
      const card = document.createElement("article");
      card.className = "card operation-card";
      card.dataset.operation = operation.id;
      const heading = document.createElement("h3");
      heading.textContent = `${operation.proposal.tool} · ${operation.state}`;
      const details = document.createElement("pre");
      details.textContent = `Operation: ${operation.id}\nProposed action:\n${json(operation.proposal.arguments)}\n${operation.proposal.diff || json(operation.proposal.command)}\nRevision binding:\n${json(operation.proposal.revisions)}`;
      card.append(heading, details);
      if (operation.result || operation.notice) {
        const result = document.createElement("pre");
        result.textContent =
          operation.notice || `Recorded outcome:\n${json(operation.result)}`;
        card.append(result);
      }
      if (operation.state === "pending" && task.status === "running") {
        for (const decision of ["allow", "deny"]) {
          const button = document.createElement("button");
          button.disabled = decisionsInFlight.has(operation.id);
          button.textContent =
            decision === "allow" ? "Allow this action" : "Deny this action";
          button.addEventListener("click", async () => {
            if (decisionsInFlight.has(operation.id)) return;
            decisionsInFlight.add(operation.id);
            const originFocus = document.activeElement;
            card.querySelectorAll("button").forEach((b) => (b.disabled = true));
            try {
              await api(`tasks/${encodeURIComponent(task.id)}/approval`, {
                id: operation.id,
                decision,
              });
              if (selected === task.id) {
                set("control-error", "");
                if (
                  document.activeElement === originFocus ||
                  document.activeElement === document.body
                )
                  $("task-title").focus();
              }
            } catch (error) {
              decisionsInFlight.delete(operation.id);
              if (selected === task.id) {
                set("control-error", error.message);
                card
                  .querySelectorAll("button")
                  .forEach((b) => (b.disabled = false));
                if (
                  document.activeElement === originFocus ||
                  document.activeElement === document.body
                )
                  button.focus();
              }
            }
          });
          card.append(button);
        }
      }
      return card;
    }),
  );
  if (focused) $("task-title").focus();
}

$("stop-task").addEventListener("click", async () => {
  const id = current?.id;
  if (!id) return;
  $("stop-task").disabled = true;
  const originFocus = document.activeElement;
  try {
    const response = await api(`tasks/${encodeURIComponent(id)}/stop`, {});
    if (selected === id) {
      set("control-error", "");
      renderTask(response.task);
      if (
        document.activeElement === originFocus ||
        document.activeElement === document.body
      )
        $("task-title").focus();
    }
  } catch (error) {
    if (selected === id) {
      set("control-error", error.message);
      $("stop-task").disabled = false;
    }
  }
});

function renderProgress(task) {
  const anchor = readingAnchor();
  const area = $("live-activity");
  const viewport = $("output-scroll");
  const follow =
    viewport.scrollHeight - viewport.scrollTop - viewport.clientHeight < 40;
  const pageBottom =
    window.scrollY + window.innerHeight >=
    document.documentElement.scrollHeight - 40;
  const before = area.textContent;
  if (area.dataset.task !== task.id) {
    area.replaceChildren();
    area.dataset.task = task.id;
  }
  const requests = task.progress?.requests || [];
  while (area.children.length > requests.length) area.lastElementChild.remove();
  if (task.progress?.notice) set("generation-note", task.progress.notice);
  for (const [index, request] of requests.entries()) {
    let section = area.children[index];
    if (!section) {
      section = document.createElement("section");
      section.className = "stream-message";
      const title = document.createElement("h4");
      const output = document.createElement("pre");
      output.className = "stream-text";
      const tools = document.createElement("div");
      section.append(title, output, tools);
      area.append(section);
    }
    const state =
      !active.has(task.status) && request.state === "receiving"
        ? "incomplete"
        : request.state;
    section.children[0].textContent = `Model turn ${index + 1} · ${state}${state === "receiving" ? " · partial" : ""}`;
    const output = section.children[1];
    output.textContent = request.text || "No assistant text in this turn.";
    const cards = section.children[2];
    while (cards.children.length > request.tools.length)
      cards.lastElementChild.remove();
    for (const [toolIndex, call] of request.tools.entries()) {
      let card = cards.children[toolIndex];
      if (!card) {
        card = document.createElement("details");
        card.className = "tool-card";
        const summary = document.createElement("summary");
        const args = document.createElement("pre");
        const result = document.createElement("pre");
        const evidence = document.createElement("button");
        evidence.textContent = "View execution evidence";
        evidence.addEventListener("click", () =>
          openArtifact(task.id, "trajectory"),
        );
        card.append(summary, args, result, evidence);
        cards.append(card);
      }
      card.dataset.callId = call.call_id || "";
      card.children[0].textContent = `${call.name || "Tool request"} · ${call.status}`;
      card.children[1].textContent = `Call: ${call.call_id || "identity pending"}\nArguments${call.status === "arguments incomplete" ? " (partial; never executed)" : ""}:\n${call.arguments || ""}`;
      card.children[2].textContent = call.result
        ? json(call.result)
        : call.error
          ? json(call.error)
          : "No execution result yet.";
      card.dataset.state = call.status;
      card.children[3].hidden = !task.artifacts.includes("trajectory");
    }
  }
  if (active.has(task.status) && requests.length) {
    const last = requests.at(-1);
    renderAnswer(
      last.text ||
        "Tool request received; waiting for the next model response…",
      false,
    );
    set(
      "generation-note",
      "Live provider output · partial until Apollo records completion. Tool arguments are display-only until fully validated.",
    );
  }
  if (area.textContent !== before) {
    if (follow) viewport.scrollTop = viewport.scrollHeight;
    else restoreAnchor(anchor);
    show("jump-latest", !follow);
    if (pageBottom) window.scrollTo(0, document.documentElement.scrollHeight);
  }
}

$("output-scroll").addEventListener("scroll", () => {
  const area = $("output-scroll");
  show(
    "jump-latest",
    area.scrollHeight - area.scrollTop - area.clientHeight >= 40,
  );
});
$("jump-latest").addEventListener("click", () => {
  $("output-scroll").scrollTop = $("output-scroll").scrollHeight;
  show("jump-latest", false);
  $("output-scroll").focus({ preventScroll: true });
});

let artifactRequest = 0;
let artifactFocus = null;
async function openArtifact(taskId, id) {
  const request = ++artifactRequest;
  artifactFocus = document.activeElement;
  const originFocus = artifactFocus;
  show("artifact-panel", true);
  show("artifact-image", false);
  set("artifact-title", id);
  set("artifact-content", "Loading artifact…");
  try {
    const response = await fetch(
      `/api/v1/tasks/${encodeURIComponent(taskId)}/artifacts/${encodeURIComponent(id)}`,
      { signal: AbortSignal.timeout(8000) },
    );
    if (!response.ok) {
      const data = await response.json();
      throw new Error(data.error.message);
    }
    if (request !== artifactRequest || selected !== taskId) return;
    if (response.headers.get("Content-Type").startsWith("image/png")) {
      $("artifact-image").src = response.url;
      show("artifact-image", true);
      set("artifact-content", "");
    } else {
      const text = await response.text();
      if (request !== artifactRequest || selected !== taskId) return;
      set("artifact-content", text);
    }
  } catch (error) {
    if (request !== artifactRequest || selected !== taskId) return;
    set("artifact-content", error.message);
  }
  if (
    document.activeElement === originFocus ||
    document.activeElement === document.body
  ) {
    $("artifact-panel").scrollIntoView({
      behavior: "smooth",
      block: "nearest",
    });
    $("close-artifact").focus({ preventScroll: true });
  }
}

async function refresh() {
  if (refreshing) return;
  refreshing = true;
  clearTimeout(timer);
  try {
    if (!bootstrap) {
      bootstrap = await api("bootstrap");
      options(
        $("project"),
        bootstrap.projects,
        (p) => p.name,
        $("project").value,
      );
      selectProfiles();
    }
    inventory = (await api("tasks")).tasks;
    if (bootstrap.capabilities?.conversations) await refreshConversations();
    if (selected) {
      const requested = selected;
      const task = (
        await api(`tasks/${encodeURIComponent(requested)}/events?after=0`)
      ).task;
      if (
        selected === requested &&
        bootstrap.capabilities?.conversations &&
        !conversation?.tasks.some((item) => item.id === task.id)
      ) {
        const owner = task.ancestry?.conversation_id || "";
        if (owner !== conversationId) {
          // Deep links and browser history must bind input to the displayed
          // task's conversation, while branches retain their shared ancestors.
          selectConversation(owner);
          choose(task.id);
          await refreshConversations();
        }
      }
      if (selected === requested && freshTask(task)) {
        if (current?.id !== task.id) set("control-error", "");
        current = task;
        if ($("project").value !== task.project_id) {
          $("project").value = task.project_id;
          selectProfiles();
        }
        const next =
          task.id + task.status + json(task.events) + json(task.artifacts);
        if (signature !== next) {
          renderTask(task);
          signature = next;
        }
        renderProgress(task);
        renderOperations(task);
        renderRecovery(task);
        set(
          "elapsed",
          task.elapsed_s == null
            ? "Wall time unavailable"
            : `${task.elapsed_s.toFixed(1)}s task wall time`,
        );
      }
    }
    renderHistory();
    failures = 0;
    set("connection", "Connected · local service");
    show("reconnect", false);
  } catch (error) {
    failures += 1;
    set("connection", `Connection lost · ${error.message}`);
    show("reconnect", failures >= 6);
  }
  refreshing = false;
  if (failures < 6)
    timer = setTimeout(
      refresh,
      failures
        ? Math.min(10000, 1000 * 2 ** failures)
        : active.has(current?.status)
          ? 100
          : 500,
    );
}

function choose(id) {
  navigationRevision++;
  artifactRequest++;
  selected = id;
  location.hash = id;
  signature = "";
  show("artifact-panel", false);
  // One polling loop owns refresh; selection only changes its next snapshot.
}

$("project").addEventListener("change", () => {
  selectConversation("");
  selected = "";
  location.hash = "";
  current = null;
  selectProfiles();
  renderHistory();
  show("task-view", false);
  show("empty-workspace", true);
});
$("profile").addEventListener("change", selectProfiles);
$("reconnect").addEventListener("click", () => {
  failures = 0;
  refresh();
});
$("close-artifact").addEventListener("click", () => {
  artifactRequest++;
  show("artifact-panel", false);
  if (artifactFocus?.isConnected) artifactFocus.focus({ preventScroll: true });
});
$("new-task").addEventListener("click", () => {
  selectConversation("");
  selected = "";
  current = null;
  location.hash = "";
  sessionStorage.removeItem("alpha-pending");
  show("task-view", false);
  show("empty-workspace", true);
  $("prompt").value = "";
  $("prompt").focus();
  renderHistory();
});
$("task-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  if (submitting) return;
  if (conversationId) {
    await queueConversationInput();
    return;
  }
  if ($("input-mode").value !== "new") {
    set(
      "submission-error",
      "Create or select a conversation for follow-up or steering.",
    );
    show("submission-error", true);
    return;
  }
  submitting = true;
  $("submit").disabled = true;
  show("submission-error", false);
  const content = {
    project_id: $("project").value,
    profile_id: $("profile").value,
    prompt: $("prompt").value,
  };
  const navigation = navigationRevision;
  try {
    const digest = Array.from(
      new Uint8Array(
        await crypto.subtle.digest(
          "SHA-256",
          new TextEncoder().encode(JSON.stringify(content)),
        ),
      ),
    )
      .map((x) => x.toString(16).padStart(2, "0"))
      .join("");
    let pending = JSON.parse(sessionStorage.getItem("alpha-pending") || "null");
    if (!pending || pending.digest !== digest)
      pending = { digest, key: crypto.randomUUID() };
    // No credentials or prompt text in storage; a lost acknowledgement can reuse the same identity.
    sessionStorage.setItem("alpha-pending", JSON.stringify(pending));
    const data = await api("tasks", {
      ...content,
      idempotency_key: pending.key,
    });
    if (navigation === navigationRevision) {
      choose(data.task.id);
      renderTask(data.task);
    }
  } catch (error) {
    set("submission-error", error.message);
    show("submission-error", true);
  } finally {
    submitting = false;
    selectProfiles();
  }
});
$("compare-button").addEventListener("click", async () => {
  const task = current;
  const otherId = $("compare-select").value;
  const navigation = navigationRevision;
  const stillSelected = () =>
    navigation === navigationRevision &&
    selected === task?.id &&
    $("compare-select").value === otherId;
  try {
    const other = (await api(`tasks/${otherId}`)).task;
    if (!stillSelected()) return;
    const table = document.createElement("table");
    const config = (task) =>
      json({
        sampling: task.evidence.settings.sampling,
        client: task.evidence.settings.client,
        max_turns: task.evidence.settings.max_turns,
      });
    const model = (task) =>
      json({
        model: task.evidence.identity.response_model,
        artifact: task.evidence.identity.declared_model?.artifact,
        backend: task.evidence.identity.server_manifest?.backend_version,
      });
    const caption = document.createElement("caption");
    caption.textContent =
      "Differences are highlighted; different inputs, settings or models do not establish improvement. Missing measurements remain unavailable.";
    table.append(caption);
    const rows = [
      ["Record", task.id, other.id],
      ["Status", task.status, other.status],
      [
        "Input",
        task.prompt || task.evidence.outputs[0]?.input,
        other.prompt || other.evidence.outputs[0]?.input,
      ],
      [
        "Answer",
        task.evidence.outputs.map((x) => x.text).join("\n"),
        other.evidence.outputs.map((x) => x.text).join("\n"),
      ],
      ["Configuration", config(task), config(other)],
      ["Model / backend", model(task), model(other)],
      [
        "Usage (canonical generation responses)",
        json(task.evidence.usage),
        json(other.evidence.usage),
      ],
      ["Task wall time (service lifecycle)", task.elapsed_s, other.elapsed_s],
    ];
    for (const values of rows) {
      const tr = document.createElement("tr");
      if (values[1] !== values[2]) tr.className = "different";
      values.forEach((value, index) => {
        const cell = document.createElement(index ? "td" : "th");
        cell.textContent = value ?? "Unavailable";
        tr.append(cell);
      });
      table.append(tr);
    }
    $("comparison").replaceChildren(table);
  } catch (error) {
    if (stillSelected()) set("comparison", error.message);
  }
});
window.addEventListener("hashchange", () => {
  if (location.hash === "#workspace") return;
  const id = location.hash.slice(1);
  // choose/selectConversation already applied their own fragment change.
  // Its queued browser event must not invalidate a subsequently submitted task.
  if (id === selected) return;
  navigationRevision++;
  artifactRequest++;
  show("artifact-panel", false);
  selected = id;
  signature = "";
});
async function refreshConversations() {
  const list = await api("conversations");
  set("conversation-notice", (list.notices || []).join(" "));
  options(
    $("conversation-select"),
    [
      { id: "", title: "Independent task" },
      ...list.conversations.filter((c) => c.project_id === $("project").value),
    ],
    (c) => c.title,
    conversationId,
  );
  if (!conversationId) return;
  const requested = conversationId;
  const data = (await api(`conversations/${requested}`)).conversation;
  if (requested !== conversationId) return;
  conversation = data;
  $("project").value = data.project_id;
  selectProfiles();
  $("profile").value = data.profile_id;
  inputMode();
  if (!selected && data.tasks.length) choose(data.tasks.at(-1).id);
  const next =
    json(data) +
    json(inventory.filter((t) => active.has(t.status)).map((t) => t.id));
  if (next === conversationSignature) return;
  conversationSignature = next;
  show("conversation-panel", true);
  set("conversation-title", data.title);
  set("conversation-workspace", data.workspace_notice);
  renderContext(data);
  set(
    "conversation-ancestry",
    data.parent
      ? `Branch of ${data.parent.conversation_id} at completed task ${data.parent.task_id}. Shared history; independent subsequent messages.`
      : "Root conversation · committed answers are branch boundaries.",
  );
  options(
    $("branch-boundary"),
    data.tasks.filter((t) => t.status === "completed"),
    (t) => t.title,
    $("branch-boundary").value,
  );
  $("branch-conversation").disabled =
    !$("branch-boundary").value || data.tasks.some((t) => active.has(t.status));
  const historyKey = json(
    data.tasks.map((task) => [
      task.id,
      task.status,
      task.title,
      task.evidence.outputs,
    ]),
  );
  if ($("conversation-history").dataset.content !== historyKey) {
    $("conversation-history").dataset.content = historyKey;
    $("conversation-history").replaceChildren(
      ...data.tasks.map((task) => {
        const section = document.createElement("section");
        const button = document.createElement("button");
        button.textContent = `${task.status} · ${task.title} · execution evidence`;
        button.addEventListener("click", () => choose(task.id));
        const text = document.createElement("pre");
        text.textContent =
          task.evidence.outputs.map((o) => o.text).join("\n") ||
          "No completed answer.";
        section.append(button, text);
        return section;
      }),
    );
  }
  const pendingKey = json([
    data.inputs,
    inventory.some((t) => active.has(t.status)),
  ]);
  if ($("conversation-pending").dataset.content !== pendingKey) {
    $("conversation-pending").dataset.content = pendingKey;
    $("conversation-pending").replaceChildren(
      ...data.inputs.map((item) => {
        const section = document.createElement("section");
        section.dataset.inputId = item.id;
        const text = document.createElement("p");
        text.textContent = `${item.state} · ${item.mode === "steer" ? "Stop / new attempt" : item.mode === "answer" ? "Answer from history / no tools" : "Follow-up"} · ${item.prompt}`;
        section.append(text);
        if (item.state === "queued") {
          for (const action of ["apply", "remove"]) {
            const button = document.createElement("button");
            button.textContent =
              action === "apply"
                ? "Apply pending input"
                : "Remove pending input";
            button.disabled =
              action === "apply" && inventory.some((t) => active.has(t.status));
            button.addEventListener("click", () =>
              conversationAction(action, { id: item.id }, requested),
            );
            section.append(button);
          }
        }
        return section;
      }),
    );
  }
}

async function conversationAction(action, body, id = conversationId) {
  const submittedRevision = contextRevision;
  try {
    const data = await api(`conversations/${id}/${action}`, body);
    if (id !== conversationId) return;
    set("conversation-error", "");
    if (action === "context" && submittedRevision === contextRevision) {
      contextDirty = false;
      contextSignature = "";
      localStorage.removeItem(`alpha-context-draft:${id}`);
    }
    if (action === "branch") selectConversation(data.conversation.id);
    if (action === "apply" && data.conversation.tasks.length)
      choose(data.conversation.tasks.at(-1).id);
    conversationSignature = "";
  } catch (error) {
    if (id === conversationId) set("conversation-error", error.message);
  }
}

function renderContext(data) {
  let config = data.context;
  if (!config) return;
  const key = json([data.id, config, data.project_notes]);
  if (key !== contextSignature && !contextDirty) {
    const draft = localStorage.getItem(`alpha-context-draft:${data.id}`);
    if (draft) {
      try {
        config = JSON.parse(draft);
        contextDirty = true;
      } catch {
        localStorage.removeItem(`alpha-context-draft:${data.id}`);
      }
    }
    contextSignature = key;
    $("context-enabled").checked = config.enabled;
    $("context-budget").value = config.budget_tokens;
    $("context-constraints").value = config.constraints;
    $("project-notes").replaceChildren(
      ...(data.project_notes || []).map((note) => {
        const section = document.createElement("section");
        const text = document.createElement("p");
        text.textContent = note.entry.content;
        const label = document.createElement("label");
        const checkbox = document.createElement("input");
        checkbox.type = "checkbox";
        checkbox.dataset.memoryId = note.id;
        checkbox.checked = config.memory_ids.includes(note.id);
        checkbox.addEventListener("change", dirtyContext);
        label.append(checkbox, " Include in future requests (save settings)");
        const remove = document.createElement("button");
        remove.textContent = "Remove project note";
        remove.addEventListener("click", () =>
          conversationAction("remove-memory", { id: note.id }, data.id),
        );
        section.append(text, label, remove);
        return section;
      }),
    );
  }
  set(
    "context-settings-note",
    contextDirty
      ? "Unsaved context choices. Save before Apply."
      : `Profile ${data.profile_id} · ${config.enabled ? "bounded context enabled" : "ordinary history; bounded context off"}. Counting happens before each generation.`,
  );
  set("memory-error", data.memory_error || "");
  const report = data.context_report;
  const last = report?.requests?.at(-1);
  set(
    "context-status",
    last
      ? `${last.status} · input ${last.input_tokens ?? "unknown"} + output reserve ${last.output_reserved} + margin ${last.margin_tokens} / ${last.budget_tokens}. ${report.summary ? `Extractive compaction covers ${report.sources.length} completed tasks.` : "No compaction."} ${last.error || "Preflight count; actual usage is recorded separately."}`
      : "No bounded request recorded. Saving settings or notes does not invoke the model.",
  );
  set("context-report", report ? json(report) : "No context evidence yet.");
  set(
    "context-summary",
    report?.summary ||
      "No compaction was needed. Original history remains available.",
  );
}

function dirtyContext() {
  contextRevision++;
  contextDirty = true;
  localStorage.setItem(
    `alpha-context-draft:${conversationId}`,
    JSON.stringify(contextForm()),
  );
  set("context-settings-note", "Unsaved context choices. Save before Apply.");
}
function contextForm() {
  return {
    enabled: $("context-enabled").checked,
    budget_tokens: Number($("context-budget").value),
    constraints: $("context-constraints").value,
    memory_ids: [...$("project-notes").querySelectorAll("input:checked")].map(
      (input) => input.dataset.memoryId,
    ),
  };
}
for (const id of ["context-enabled", "context-budget", "context-constraints"]) {
  $(id).addEventListener("input", dirtyContext);
}
$("save-context").addEventListener("click", () =>
  conversationAction("context", {
    enabled: $("context-enabled").checked,
    budget_tokens: Number($("context-budget").value),
    constraints: $("context-constraints").value,
    memory_ids: [...$("project-notes").querySelectorAll("input:checked")].map(
      (input) => input.dataset.memoryId,
    ),
  }),
);
$("save-memory").addEventListener("click", () =>
  conversationAction("save-memory", { content: $("memory-content").value }),
);

async function queueConversationInput() {
  const id = conversationId;
  const prompt = $("prompt").value;
  if (
    !conversation ||
    conversation.id !== id ||
    $("input-mode").value === "new"
  ) {
    set(
      "submission-error",
      "Wait for the selected conversation, or choose New task for independent input.",
    );
    show("submission-error", true);
    return;
  }
  const body = {
    prompt,
    mode: $("input-mode").value,
    head: conversation.tasks.at(-1)?.id || null,
  };
  const key = `alpha-input:${id}`;
  let saved = JSON.parse(localStorage.getItem(key) || "null");
  if (!saved || saved.fingerprint !== json(body))
    saved = { id: crypto.randomUUID(), fingerprint: json(body) };
  localStorage.setItem(key, json(saved));
  submitting = true;
  try {
    await api(`conversations/${id}/input`, { ...body, id: saved.id });
    localStorage.removeItem(key);
    if (id === conversationId && $("prompt").value === prompt) {
      $("prompt").value = "";
      saveDraft();
      show("submission-error", false);
    }
    conversationSignature = "";
  } catch (error) {
    if (id === conversationId) {
      set("submission-error", error.message);
      show("submission-error", true);
    }
  } finally {
    submitting = false;
  }
}

$("prompt").addEventListener("input", saveDraft);
$("memory-content").addEventListener("input", () => {
  localStorage.setItem(
    `alpha-note-draft:${conversationId}`,
    $("memory-content").value,
  );
});
$("prompt").addEventListener("keydown", (event) => {
  if (
    (event.metaKey || event.ctrlKey) &&
    event.key === "Enter" &&
    !event.isComposing
  ) {
    event.preventDefault();
    if (!$("submit").disabled) $("task-form").requestSubmit();
  }
});
$("conversation-select").addEventListener("change", () =>
  selectConversation($("conversation-select").value),
);
$("create-conversation").addEventListener("click", async () => {
  const previous = conversationId;
  const body = {
    id: crypto.randomUUID(),
    title: $("conversation-name").value,
    project_id: $("project").value,
    profile_id: $("profile").value,
  };
  try {
    const data = await api("conversations", body);
    if (previous === conversationId) selectConversation(data.conversation.id);
  } catch (error) {
    set("submission-error", error.message);
    show("submission-error", true);
  }
});
$("rename-conversation").addEventListener("click", () =>
  conversationAction("rename", { title: $("conversation-name").value }),
);
$("branch-conversation").addEventListener("click", () =>
  conversationAction("branch", {
    id: crypto.randomUUID(),
    task_id: $("branch-boundary").value,
    title: $("conversation-name").value + " branch",
  }),
);
$("prompt").value = localStorage.getItem(draftKey(conversationId)) || "";
$("memory-content").value =
  localStorage.getItem(`alpha-note-draft:${conversationId}`) || "";
inputMode();
refresh();
