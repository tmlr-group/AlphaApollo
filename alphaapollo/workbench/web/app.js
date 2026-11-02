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
let draftRevision = 0;
let conversationList = [];
let modelInventory = null;
let modelPolling = false;
let modelFresh = false;
let modelRevision = 0;
let modelPollError = "";
let modelOpener = null;
let preparingModel = null;
const modelErrors = new Map();
const modelDrafts = new Map();
const modelPending = new Set();
const taskView = $("task-view");
let transcriptSignature = "";
const draftKey = (id) => `alpha-draft:${id || "independent"}`;
function saveDraft() {
  localStorage.setItem(draftKey(conversationId), $("prompt").value);
}
function inputMode() {
  if (!conversationId) $("input-mode").value = "new";
  else if ($("input-mode").value === "new") $("input-mode").value = "followup";
  set("composer-title", "Message Apollo");
  set(
    "input-mode-note",
    conversationId
      ? "Continue this chat. History is included within the profile’s context limits."
      : selected
        ? "This is an independent run. Choose New chat to start a conversation; this run is not included."
        : supportsChat()
          ? ""
          : "Independent execution · this profile does not carry chat history.",
  );
  $("profile").disabled = Boolean(conversationId);
  $("use-current-setup").disabled =
    submitting ||
    capabilityChanging ||
    !conversation?.tasks.length ||
    conversation.tasks.some((task) => active.has(task.status)) ||
    conversation.inputs.some((item) => item.state === "queued");
  const profile = bootstrap?.profiles.find(
    (p) => p.id === $("profile").value && p.project_id === $("project").value,
  );
  $("submit").disabled = submitting || capabilityChanging || !profile;
  show("enable-python", Boolean(profile?.python_profile_id));
  $("enable-python").disabled =
    submitting ||
    capabilityChanging ||
    Boolean(conversation?.tasks.some((t) => active.has(t.status))) ||
    Boolean(conversation?.inputs.some((i) => i.state === "queued"));
  set(
    "python-scope",
    profile?.python_enabled
      ? "Python enabled · every program needs approval · no network or host files"
      : profile?.python_profile_id
        ? "Enable Python keeps your messages and adopts this app's current execution profile. Each program still needs approval."
        : "",
  );
  const hold = Boolean(conversationId && $("queue-only").checked);
  $("submit").setAttribute(
    "aria-label",
    hold ? "Save pending message" : "Send message",
  );
  if (hold)
    set(
      "input-mode-note",
      "Hold mode: this input will be saved, not sent. Use Send pending message when ready.",
    );
  $("prompt").placeholder = conversationId
    ? "Ask a follow-up…"
    : "Message Apollo…";
  renderModelCaption();
}
function supportsChat() {
  return Boolean(
    $("chat-enabled").checked &&
    bootstrap?.capabilities?.conversations &&
    bootstrap.profiles.find(
      (p) => p.project_id === $("project").value && p.id === $("profile").value,
    )?.conversation_supported,
  );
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
  $("queue-only").checked = false;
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
  show("run-details", false);
  show("submission-error", false);
  set("conversation-error", "");
  set("python-error", "");
  show("artifact-panel", false);
  show("conversation-panel", Boolean(id));
  inputMode();
  set("page-title", id ? "Loading chat…" : "New chat");
  renderTranscript();
  closeSidebar();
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
function renderAnswer(text, completed, target = $("answer")) {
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
let capabilityChanging = false;

async function api(path, body, timeout = 8000) {
  const response = await fetch(`/api/v1/${path}`, {
    method: body ? "POST" : "GET",
    credentials: "same-origin",
    headers: body
      ? { "Content-Type": "application/json", "X-Alpha-Request": "1" }
      : {},
    body: body ? JSON.stringify(body) : undefined,
    signal: AbortSignal.timeout(timeout),
  });
  const data = await response.json();
  if (!response.ok) {
    if (data.error?.code === "session_required")
      await fetch("/", { credentials: "same-origin" });
    const error = new Error(
      data.error?.message ?? `Request failed (${response.status}).`,
    );
    error.code = data.error?.code;
    error.status = response.status;
    throw error;
  }
  if (data.api_version !== 1)
    throw new Error("Unsupported API version. Reload the workbench.");
  return data;
}

async function sendWithModel(path, body, profile, stillCurrent) {
  try {
    return await api(path, body);
  } catch (error) {
    // Only a definite pre-admission rejection is safe to retry automatically.
    // Applied messages and lost acknowledgements keep the existing ID contract.
    if (error.code !== "model_not_ready") throw error;
    const id = bootstrap.profiles.find(
      (p) =>
        p.project_id === profile?.project_id && p.id === profile?.profile_id,
    )?.model_id;
    if (!id || preparingModel || modelPending.has(id)) throw error;
    preparingModel = id;
    modelPending.add(id);
    modelRevision++;
    const deadline = Date.now() + 120000;
    let attempted = false;
    const check = () => {
      if (!stillCurrent())
        throw new Error(
          "Message was not sent because the chat or draft changed while loading. Send again when ready.",
        );
      if (Date.now() >= deadline)
        throw new Error(
          "Model loading took too long. Your message is retained; check Local models and retry. The server may still be loading.",
        );
    };
    try {
      renderModels();
      while (true) {
        check();
        modelInventory = await api(
          "models",
          undefined,
          Math.max(1, Math.min(8000, deadline - Date.now())),
        );
        modelFresh = true;
        modelPollError = "";
        renderModels();
        check();
        const model = modelInventory.models.find((m) => m.id === id);
        if (!model)
          throw new Error(
            "This model is no longer registered. Select an available profile.",
          );
        if (["loaded", "sleeping"].includes(model.state)) break;
        if (model.state === "unloaded" && !attempted) {
          attempted = true;
          await api(
            `models/${encodeURIComponent(id)}/load`,
            {},
            Math.max(1, Math.min(8000, deadline - Date.now())),
          );
        } else if (model.state === "loading") {
          // Share an existing load, but never restart a failed load in this send.
          attempted = true;
        } else {
          throw new Error(
            model.error ||
              "Model is not available for automatic loading. Check Local models, then retry your retained message.",
          );
        }
        await new Promise((resolve) => setTimeout(resolve, 500));
      }
      check();
      return await api(path, body);
    } finally {
      preparingModel = null;
      modelPending.delete(id);
      modelRevision++;
      renderModels();
    }
  }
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
  $("submit").disabled = submitting || capabilityChanging || !profile;
  inputMode();
}

const modelStates = {
  loaded: "Loaded",
  sleeping: "Sleeping",
  loading: "Loading…",
  unloading: "Unloading…",
  unloaded: "Unloaded",
  external: "Externally managed",
  unavailable: "Status unavailable",
};
function renderModelCaption() {
  const profile = bootstrap?.profiles.find(
    (p) => p.id === $("profile").value && p.project_id === $("project").value,
  );
  const model = modelInventory?.models.find((m) => m.id === profile?.model_id);
  show("composer-model-status", Boolean(model));
  if (model)
    set(
      "composer-model-status",
      `${model.name} · ${preparingModel === model.id ? "Loading before sending…" : modelFresh ? modelStates[model.state] || "Unknown" : "Status unavailable"}${modelFresh && ["sleeping", "unloaded"].includes(model.state) && preparingModel !== model.id ? " · loads on next message" : ""}`,
    );
}
function renderModels() {
  if (!modelInventory) {
    set("model-status", modelPollError ? "Status unavailable" : "Checking…");
    set("model-error", modelPollError);
    for (const id of [
      "model-load",
      "model-unload",
      "model-apply",
      "model-cache-mib",
      "model-idle-seconds",
    ])
      $(id).disabled = true;
    return;
  }
  options(
    $("managed-model"),
    modelInventory.models,
    (m) => m.name,
    $("managed-model").value,
  );
  const model = modelInventory.models.find(
    (m) => m.id === $("managed-model").value,
  );
  const busy =
    !modelFresh ||
    Boolean(preparingModel) ||
    modelInventory.busy ||
    modelPending.has(model?.id) ||
    ["loading", "unloading"].includes(model?.state);
  const external = model?.state === "external";
  set(
    "model-status",
    model && !modelFresh
      ? "Status unavailable"
      : model
        ? modelStates[model.state] || "Unknown"
        : "No managed models registered",
  );
  set(
    "model-identity",
    model
      ? `${model.model} · ${model.quantization} · ${model.context_tokens} context tokens · 1 backend slot`
      : "",
  );
  set(
    "model-state-note",
    modelInventory.busy
      ? "A task is active or still cleaning up. Model changes are held until it settles."
      : external
        ? "This service was started outside Apollo. Its process and configuration are left untouched."
        : model?.state === "sleeping"
          ? "Weights and context are unloaded. Status checks do not wake the model."
          : model?.state === "unloaded"
            ? "Your next message loads this model automatically. You can also load it now."
            : "Unload stops this owned model server. Loading may take a few seconds.",
  );
  $("model-load").disabled =
    !model || busy || external || model.state === "loaded";
  $("model-unload").disabled = !model || busy || external || !model.owned;
  $("model-apply").disabled = !model || busy || external;
  $("model-cache-mib").disabled = !model || busy || external;
  $("model-idle-seconds").disabled = !model || busy || external;
  if (model) {
    const draft = modelDrafts.get(model.id) || {
      cache_mib: String(model.settings.cache_mib),
      idle_seconds: String(model.settings.idle_seconds),
    };
    for (const [id, key] of [
      ["model-cache-mib", "cache_mib"],
      ["model-idle-seconds", "idle_seconds"],
    ])
      if ($(id).value !== draft[key]) $(id).value = draft[key];
    set(
      "model-apply",
      model.owned ? "Apply and restart model" : "Apply settings",
    );
    set(
      "model-effective",
      `Configured: ${model.settings.cache_mib} MiB cache, ${model.settings.idle_seconds || "disabled"} idle seconds. ${model.confirmed ? `Backend confirms ${model.confirmed.context_tokens} context tokens and ${model.confirmed.parallel} slot. Cache and idle settings are recorded launch arguments.` : "No current backend confirmation."} Changes require an explicit setup update for existing chats.`,
    );
  }
  set(
    "model-error",
    modelPollError || modelErrors.get(model?.id) || model?.error || "",
  );
  const storage = modelInventory.storage;
  set(
    "storage-location",
    storage
      ? `${storage.persistence === "persistent" ? "Persistent local directory" : "Temporary directory — migrate before relying on long-term history"}: ${storage.path}`
      : "Storage location unavailable",
  );
  set("storage-scope", storage?.scope || "");
  renderModelCaption();
}
async function pollModels() {
  if (
    modelPolling ||
    modelPending.size ||
    !bootstrap ||
    (!bootstrap.capabilities?.model_management && !$("model-manager").open)
  )
    return;
  modelPolling = true;
  const revision = modelRevision;
  try {
    const result = await api("models");
    if (revision !== modelRevision) return;
    modelInventory = result;
    modelFresh = true;
    modelPollError = "";
    renderModels();
  } catch (error) {
    if (revision !== modelRevision) return;
    modelFresh = false;
    modelPollError = `Model status unavailable: ${error.message}`;
    renderModels();
  } finally {
    modelPolling = false;
  }
}
function openModels() {
  modelOpener = document.activeElement;
  closeDetails();
  set("model-error", "");
  $("model-manager").showModal();
  renderModels();
  pollModels();
}
async function modelAction(action, body) {
  const id = $("managed-model").value;
  if (!id || preparingModel || modelPending.has(id)) return;
  modelPending.add(id);
  modelRevision++;
  modelErrors.delete(id);
  set("model-error", "");
  renderModels();
  try {
    const result = await api(
      `models/${encodeURIComponent(id)}/${action}`,
      body,
    );
    if (action === "settings") modelDrafts.delete(id);
    const index = modelInventory.models.findIndex((m) => m.id === id);
    if (index >= 0) modelInventory.models[index] = result.model;
  } catch (error) {
    modelErrors.set(id, error.message);
  } finally {
    modelRevision++;
    modelPending.delete(id);
    renderModels();
  }
}
$("models-toggle").addEventListener("click", openModels);
$("composer-model-status").addEventListener("click", openModels);
$("models-close").addEventListener("click", () => $("model-manager").close());
$("model-manager").addEventListener("close", () => {
  const target =
    modelOpener?.isConnected && modelOpener.getClientRects().length
      ? modelOpener
      : $("prompt");
  target.focus();
});
$("managed-model").addEventListener("change", () => {
  set("model-error", "");
  renderModels();
});
for (const id of ["model-cache-mib", "model-idle-seconds"])
  $(id).addEventListener("input", () =>
    modelDrafts.set($("managed-model").value, {
      cache_mib: $("model-cache-mib").value,
      idle_seconds: $("model-idle-seconds").value,
    }),
  );
$("model-load").addEventListener("click", () => modelAction("load", {}));
$("model-unload").addEventListener("click", () => modelAction("unload", {}));
$("model-settings").addEventListener("submit", (event) => {
  event.preventDefault();
  const cache = Number($("model-cache-mib").value),
    idle = Number($("model-idle-seconds").value);
  if (
    !Number.isInteger(cache) ||
    cache < 0 ||
    cache > 2048 ||
    !Number.isInteger(idle) ||
    idle < 0 ||
    idle > 3600 ||
    (idle > 0 && idle < 5)
  ) {
    modelErrors.set(
      $("managed-model").value,
      "Use cache 0–2,048 MiB and idle 0 (disabled) or 5–3,600 seconds.",
    );
    renderModels();
    return;
  }
  modelAction("settings", { cache_mib: cache, idle_seconds: idle });
});
setInterval(pollModels, 2000);

function activityTime(item) {
  return Math.max(
    0,
    ...[
      item.created_at,
      item.started_at,
      item.ended_at,
      ...(item.events || []).map((event) => event.at),
    ].map((value) => {
      const time = typeof value === "string" ? Date.parse(value) : NaN;
      return Number.isFinite(time) ? time : 0;
    }),
  );
}

function renderHistory() {
  const tasks = inventory
    .filter((t) => t.project_id === $("project").value)
    .sort(
      (a, b) => activityTime(b) - activityTime(a) || a.id.localeCompare(b.id),
    );
  const chats = conversationList.filter(
    (c) => c.project_id === $("project").value,
  );
  const rows = [
    ...chats.map((chat) => {
      const runs = tasks.filter((t) => t.ancestry?.conversation_id === chat.id);
      const latest = runs[0];
      return {
        id: chat.id,
        title: chat.title,
        status: latest?.status || "Chat",
        active: chat.id === conversationId,
        conversation: true,
        activityAt: Math.max(
          activityTime(chat),
          latest ? activityTime(latest) : 0,
        ),
      };
    }),
    ...tasks
      .filter((t) => !t.ancestry?.conversation_id)
      .map((task) => ({
        ...task,
        active: !conversationId && task.id === selected,
        activityAt: activityTime(task),
        status: `Independent · ${task.status}`,
      })),
  ].sort((a, b) => b.activityAt - a.activityAt || a.id.localeCompare(b.id));
  const query = $("history-search").value.trim().toLocaleLowerCase();
  const visible = rows.filter((r) =>
    String(r.title || r.id)
      .toLocaleLowerCase()
      .includes(query),
  );
  set("history-count", rows.length);
  show("history-empty", !visible.length);
  set(
    "history-empty",
    query
      ? "No matching chats."
      : "Start a conversation. Find it here anytime.",
  );
  const next = json(visible);
  if (next !== historySignature) {
    historySignature = next;
    const focusedId = document.activeElement?.dataset.historyId;
    $("history").replaceChildren(
      ...visible.map((task) => {
        const button = document.createElement("button");
        button.className = `history-item${task.active ? " selected" : ""}`;
        button.dataset.historyId = task.id;
        button.setAttribute("aria-current", task.active ? "true" : "false");
        const title = document.createElement("span");
        title.textContent = task.title || task.id;
        button.title = task.title || task.id;
        button.append(title);
        const status = document.createElement("small");
        status.textContent = task.status;
        button.append(status);
        button.addEventListener("click", () => {
          if (task.conversation) selectConversation(task.id);
          else {
            selectConversation("");
            choose(task.id);
          }
          closeSidebar();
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

// Only the selected chat is projected here. The live task DOM is reused so
// polling never discards expanded tool cards, selection or keyboard focus.
function renderTranscript() {
  const tasks = conversation?.id === conversationId ? conversation.tasks : [];
  const key = json([
    conversationId,
    selected,
    tasks.map((t) => [t.id, t.status, t.prompt, t.evidence.outputs]),
  ]);
  if (key === transcriptSignature) return;
  transcriptSignature = key;
  const container = $("conversation-history");
  const wanted = [];
  for (const task of tasks) {
    if (task.id === selected) {
      wanted.push(taskView);
      continue;
    }
    let row = [...container.children].find(
      (node) => node.dataset.taskId === task.id,
    );
    const rowKey = json([task.status, task.prompt, task.evidence.outputs]);
    if (!row || row.dataset.content !== rowKey) {
      row = document.createElement("section");
      row.dataset.taskId = task.id;
      row.dataset.content = rowKey;
      const user = document.createElement("article");
      user.className = "message user-message";
      const prompt = document.createElement("pre");
      prompt.textContent =
        task.prompt || task.evidence.outputs[0]?.input || task.title;
      user.append(prompt);
      const assistant = document.createElement("article");
      assistant.className = "message assistant-message";
      const label = document.createElement("div");
      label.className = "assistant-label";
      const logo = document.createElement("img");
      logo.src = "/apollo.png";
      logo.alt = "";
      const name = document.createElement("strong");
      name.textContent = "Apollo";
      label.append(logo, name);
      const answer = document.createElement("div");
      answer.className = "historical-answer";
      renderAnswer(
        task.evidence.outputs
          .map((o) => o.text)
          .filter(Boolean)
          .join("\n\n") ||
          (active.has(task.status)
            ? "Response in progress…"
            : "No usable answer recorded."),
        !active.has(task.status),
        answer,
      );
      const inspect = document.createElement("button");
      inspect.className = "quiet";
      inspect.textContent = `View run details · ${task.status}`;
      inspect.addEventListener("click", () => {
        choose(task.id);
        openDetails();
      });
      assistant.append(label, answer, inspect);
      row.append(user, assistant);
    }
    wanted.push(row);
  }
  if (!wanted.includes(taskView)) wanted.push(taskView);
  for (const child of [...container.children])
    if (!wanted.includes(child)) child.remove();
  wanted.forEach((node, index) => {
    if (container.children[index] !== node)
      container.insertBefore(node, container.children[index] || null);
  });
  show("empty-workspace", !selected && !tasks.length);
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
  show("run-details", true);
  show("empty-workspace", false);
  set("task-title", task.title);
  set("page-title", conversation?.title || task.title);
  inputMode();
  renderTranscript();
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
  show(
    "recovery-panel",
    Boolean(
      task.recovery?.available ||
      task.recovery?.new_attempt ||
      (task.status === "running" && !task.ancestry),
    ),
  );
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
const revealedPythonActivity = new Set();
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
      const python = operation.proposal.tool === "run_python";
      details.textContent = python
        ? operation.proposal.arguments.code
        : `Operation: ${operation.id}\nProposed action:\n${json(operation.proposal.arguments)}\n${operation.proposal.diff || json(operation.proposal.command)}\nRevision binding:\n${json(operation.proposal.revisions)}`;
      card.append(heading, details);
      if (python) {
        const scope = document.createElement("p");
        scope.className = "fine";
        scope.textContent = `This program only · disposable Docker container · no network or host files · ${operation.proposal.timeout_s}s maximum · 256 MiB memory · 1 CPU · 32 processes. Standard library only; files are discarded afterwards.`;
        card.append(scope);
      }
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
    $("chat-scroll").scrollHeight -
      $("chat-scroll").scrollTop -
      $("chat-scroll").clientHeight <
    40;
  const before = area.textContent;
  if (area.dataset.task !== task.id) {
    area.replaceChildren();
    area.dataset.task = task.id;
  }
  const requests = task.progress?.requests || [];
  for (const [index, request] of requests.entries()) {
    const identity = `${task.id}:${request.request_id || index}`;
    if (
      request.tools.some((call) => call.name === "run_python") &&
      !revealedPythonActivity.has(identity)
    ) {
      revealedPythonActivity.add(identity);
      $("activity-details").open = true;
    }
  }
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
    if (pageBottom) $("chat-scroll").scrollTop = $("chat-scroll").scrollHeight;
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
  openDetails();
  const drawerFocus = document.activeElement;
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
    document.activeElement === drawerFocus ||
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

function choose(id, automatic = false) {
  if (!automatic) navigationRevision++;
  artifactRequest++;
  selected = id;
  location.hash = id;
  signature = "";
  show("artifact-panel", false);
  if (current?.id !== id) {
    const known = conversation?.tasks.find((task) => task.id === id);
    if (known) renderTask(known);
    else {
      current = null;
      show("task-view", false);
      show("run-details", false);
    }
  }
  renderTranscript();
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
$("enable-python").addEventListener("click", async () => {
  if (capabilityChanging) return;
  const profile = bootstrap.profiles.find(
    (p) => p.id === $("profile").value && p.project_id === $("project").value,
  );
  if (!profile?.python_profile_id) return;
  const origin = conversationId;
  const revision = navigationRevision;
  capabilityChanging = true;
  inputMode();
  set("python-error", "");
  try {
    if (origin) {
      await api(`conversations/${origin}/enable-python`, {
        profile_id: profile.python_profile_id,
        head: conversation?.tasks.at(-1)?.id || null,
      });
      if (conversationId === origin && navigationRevision === revision)
        await refreshConversations();
    } else {
      $("profile").value = profile.python_profile_id;
      selectProfiles();
    }
  } catch (error) {
    if (conversationId === origin && navigationRevision === revision)
      set("python-error", error.message);
  } finally {
    capabilityChanging = false;
    inputMode();
  }
});
$("use-current-setup").addEventListener("click", async () => {
  if (capabilityChanging || !conversationId) return;
  const origin = conversationId,
    revision = navigationRevision;
  capabilityChanging = true;
  inputMode();
  set("setup-result", "Verifying unchanged model, tools and workspace files…");
  try {
    await api(`conversations/${origin}/use-current-setup`, {
      head: conversation?.tasks.at(-1)?.id || null,
    });
    if (conversationId === origin && navigationRevision === revision)
      set(
        "setup-result",
        "Current setup accepted. Your history is unchanged; you can send a follow-up.",
      );
  } catch (error) {
    if (conversationId === origin && navigationRevision === revision)
      set("setup-result", error.message);
  } finally {
    capabilityChanging = false;
    inputMode();
  }
});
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
  saveDraft();
  $("prompt").focus();
  renderHistory();
});
$("task-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  if (submitting || capabilityChanging) return;
  if (conversationId || (!selected && supportsChat())) {
    await sendChatMessage();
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
  const revision = draftRevision;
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
    const data = await sendWithModel(
      "tasks",
      {
        ...content,
        idempotency_key: pending.key,
      },
      content,
      () =>
        navigation === navigationRevision &&
        revision === draftRevision &&
        content.project_id === $("project").value &&
        content.profile_id === $("profile").value,
    );
    if (navigation === navigationRevision) {
      choose(data.task.id);
      renderTask(data.task);
      // Independent execution is deliberately not presented as chat history.
      if ($("prompt").value === content.prompt) {
        $("prompt").value = "";
        saveDraft();
      }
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
  conversationList = list.conversations;
  set("conversation-notice", (list.notices || []).join(" "));
  options(
    $("conversation-select"),
    [
      { id: "", title: "New chat" },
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
  const savedSend = JSON.parse(
    localStorage.getItem(`alpha-send:${data.id}`) || "null",
  );
  if (
    savedSend &&
    data.inputs.some(
      (input) => input.id === savedSend.message.id && input.state === "removed",
    )
  ) {
    clearSend(savedSend);
  }
  $("project").value = data.project_id;
  selectProfiles();
  $("profile").value = data.profile_id;
  inputMode();
  if (!selected && data.tasks.length) choose(data.tasks.at(-1).id, true);
  renderTranscript();
  const next =
    json(data) +
    json(inventory.filter((t) => active.has(t.status)).map((t) => t.id));
  if (next === conversationSignature) return;
  conversationSignature = next;
  show("conversation-panel", true);
  set("conversation-title", data.title);
  set("page-title", data.title);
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
  const pendingKey = json([
    data.inputs,
    inventory.some((t) => active.has(t.status)),
  ]);
  if ($("conversation-pending").dataset.content !== pendingKey) {
    $("conversation-pending").dataset.content = pendingKey;
    $("conversation-pending").replaceChildren(
      ...data.inputs
        .filter((item) => item.state === "queued")
        .map((item) => {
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
                  ? "Send pending message"
                  : "Remove pending input";
              button.disabled =
                action === "apply" &&
                inventory.some((t) => active.has(t.status));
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
  if (action === "apply" && submitting) return;
  const applying = action === "apply";
  const profile = conversation?.id === id ? conversation : null;
  const submittedRevision = contextRevision;
  const submittedNavigation = navigationRevision;
  const submittedDraft = draftRevision;
  if (applying) {
    submitting = true;
    inputMode();
  }
  try {
    const path = `conversations/${id}/${action}`;
    const data = applying
      ? await sendWithModel(
          path,
          body,
          profile,
          () =>
            submittedNavigation === navigationRevision && id === conversationId,
        )
      : await api(path, body);
    let saved;
    if (action === "apply" || action === "remove") {
      const key = `alpha-send:${id}`;
      saved = JSON.parse(localStorage.getItem(key) || "null");
      if (saved?.message.id === body.id) {
        clearSend(saved);
      }
    }
    if (id !== conversationId) return;
    set("conversation-error", "");
    if (action === "context" && submittedRevision === contextRevision) {
      contextDirty = false;
      contextSignature = "";
      localStorage.removeItem(`alpha-context-draft:${id}`);
    }
    if (action === "branch") selectConversation(data.conversation.id);
    if (
      action === "apply" &&
      submittedNavigation === navigationRevision &&
      data.conversation.tasks.length
    )
      choose(data.conversation.tasks.at(-1).id);
    if (action === "apply" || action === "remove") {
      if (
        action === "apply" &&
        submittedDraft === draftRevision &&
        $("prompt").value === saved?.message.prompt
      ) {
        $("prompt").value = "";
        saveDraft();
      }
    }
    conversationSignature = "";
  } catch (error) {
    if (id === conversationId) set("conversation-error", error.message);
  } finally {
    if (applying) {
      submitting = false;
      selectProfiles();
    }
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

function clearSend(saved) {
  for (const key of [`alpha-send:${saved.conversation.id}`, saved.origin_key]) {
    if (
      key &&
      JSON.parse(localStorage.getItem(key) || "null")?.message.id ===
        saved.message.id
    )
      localStorage.removeItem(key);
  }
}

async function sendChatMessage() {
  let id = conversationId;
  const prompt = $("prompt").value;
  const hold = $("queue-only").checked;
  const revision = draftRevision;
  let navigation = navigationRevision;
  const initialKey = `alpha-send:${id || `new:${$("project").value}:${$("profile").value}`}`;
  let saved,
    stage = "prepare";
  submitting = true;
  $("submit").disabled = true;
  show("submission-error", false);
  try {
    if (!prompt.trim()) throw new Error("Enter a message before sending.");
    if (id && conversation?.id !== id)
      throw new Error(
        "This chat is still loading. Try Send again when it is ready.",
      );
    const mode = id ? $("input-mode").value : "followup";
    saved = JSON.parse(localStorage.getItem(initialKey) || "null");
    // Freeze the original head and IDs until Apply is acknowledged. In
    // particular, a lost Apply ACK must not turn a retry into a second run.
    if (
      saved &&
      (saved.message.prompt !== prompt || saved.message.mode !== mode)
    ) {
      throw new Error(
        "An earlier send is unconfirmed. Retry its original message or use Send / Remove pending message before sending a different one.",
      );
    }
    if (!saved) {
      saved = {
        conversation: {
          id: id || crypto.randomUUID(),
          title: prompt.trim().slice(0, 80) || "New chat",
          project_id: $("project").value,
          profile_id: $("profile").value,
        },
        message: {
          id: crypto.randomUUID(),
          prompt,
          mode,
          head: conversation?.tasks.at(-1)?.id || null,
        },
        create: !id,
        origin_key: initialKey,
      };
      localStorage.setItem(initialKey, json(saved));
    }
    id = saved.conversation.id;
    if (saved.create) {
      stage = "create";
      const result = await api("conversations", saved.conversation);
      if (navigation === navigationRevision) {
        const draft = $("prompt").value;
        selectConversation(id);
        conversation = result.conversation;
        $("prompt").value = draft;
        saveDraft();
        navigation = navigationRevision;
      }
      saved.create = false;
      localStorage.setItem(initialKey, json(saved));
    }
    if (!conversationId && navigation === navigationRevision) {
      const result = await api(`conversations/${id}`);
      const draft = $("prompt").value;
      selectConversation(id);
      conversation = result.conversation;
      $("prompt").value = draft;
      saveDraft();
      navigation = navigationRevision;
    }
    localStorage.setItem(`alpha-send:${id}`, json(saved));
    stage = "input";
    await api(`conversations/${id}/input`, saved.message);
    if (hold) {
      clearSend(saved);
      if (navigation === navigationRevision && revision === draftRevision) {
        $("prompt").value = "";
        saveDraft();
      }
      conversationSignature = "";
      return;
    }
    stage = "apply";
    const result = await sendWithModel(
      `conversations/${id}/apply`,
      {
        id: saved.message.id,
      },
      saved.conversation,
      () =>
        navigation === navigationRevision &&
        revision === draftRevision &&
        id === conversationId,
    );
    clearSend(saved);
    if (navigation === navigationRevision && id === conversationId) {
      conversation = result.conversation;
      const last = conversation.tasks.at(-1);
      if (last) {
        choose(last.id);
        renderTask(last);
      }
      if (revision === draftRevision && $("prompt").value === prompt) {
        $("prompt").value = "";
        saveDraft();
      }
      $("prompt").focus({ preventScroll: true });
      $("chat-scroll").scrollTop = $("chat-scroll").scrollHeight;
    }
    conversationSignature = "";
  } catch (error) {
    // A known rejection can be corrected. Uncertain transport failures keep
    // their original IDs; never equate an absent ACK with a rejected run.
    if (saved && error.status >= 400 && error.status < 500) {
      if (stage === "create") clearSend(saved);
      else if (stage === "input") {
        try {
          const recorded = (await api(`conversations/${id}`)).conversation;
          if (!recorded.inputs.some((input) => input.id === saved.message.id))
            clearSend(saved);
        } catch {
          /* Keep retry identity when reconciliation is unavailable. */
        }
      }
    }
    if (navigation === navigationRevision) {
      set("submission-error", error.message);
      show("submission-error", true);
    }
  } finally {
    submitting = false;
    selectProfiles();
  }
}

$("prompt").addEventListener("input", () => {
  draftRevision++;
  saveDraft();
  $("prompt").style.height = "auto";
  $("prompt").style.height = Math.min(160, $("prompt").scrollHeight) + "px";
});
$("memory-content").addEventListener("input", () => {
  localStorage.setItem(
    `alpha-note-draft:${conversationId}`,
    $("memory-content").value,
  );
});
$("prompt").addEventListener("keydown", (event) => {
  if (
    event.key === "Enter" &&
    !event.shiftKey &&
    !event.isComposing &&
    event.keyCode !== 229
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
let detailsFocus = null;
const overlayDetails = matchMedia("(max-width: 1199px)");
function updateDetailsMode() {
  const modal = !$("inspector").hidden && overlayDetails.matches;
  $("workspace").inert = modal;
  $("sidebar").inert = modal;
  if (modal) {
    $("inspector").setAttribute("role", "dialog");
    $("inspector").setAttribute("aria-modal", "true");
    if (!$("inspector").contains(document.activeElement))
      $("close-details").focus();
  } else {
    $("inspector").removeAttribute("role");
    $("inspector").removeAttribute("aria-modal");
  }
}
overlayDetails.addEventListener("change", updateDetailsMode);
function openDetails() {
  if ($("inspector").hidden) detailsFocus = document.activeElement;
  show("inspector", true);
  $("details-toggle").setAttribute("aria-expanded", "true");
  updateDetailsMode();
}
function closeDetails() {
  show("inspector", false);
  $("details-toggle").setAttribute("aria-expanded", "false");
  updateDetailsMode();
  (detailsFocus?.isConnected ? detailsFocus : $("details-toggle")).focus({
    preventScroll: true,
  });
}
function closeSidebar() {
  $("sidebar").classList.remove("open");
  $("sidebar-toggle").setAttribute("aria-expanded", "false");
}
$("details-toggle").addEventListener("click", () =>
  $("inspector").hidden ? openDetails() : closeDetails(),
);
$("inspect-response").addEventListener("click", openDetails);
$("close-details").addEventListener("click", closeDetails);
$("sidebar-toggle").addEventListener("click", () => {
  const open = $("sidebar").classList.toggle("open");
  $("sidebar-toggle").setAttribute("aria-expanded", String(open));
});
document.addEventListener("keydown", (event) => {
  if ($("model-manager").open) return;
  if (event.key === "Tab" && !$("inspector").hidden && overlayDetails.matches) {
    const controls = [
      ...$("inspector").querySelectorAll(
        "button, input, select, textarea, summary, a[href]",
      ),
    ].filter((node) => !node.disabled && node.getClientRects().length);
    const first = controls[0],
      last = controls.at(-1);
    if (
      (event.shiftKey && document.activeElement === first) ||
      (!event.shiftKey && document.activeElement === last)
    ) {
      event.preventDefault();
      (event.shiftKey ? last : first)?.focus();
    }
  }
  if (event.key === "Escape") {
    if (!$("inspector").hidden) closeDetails();
    if ($("sidebar").classList.contains("open")) {
      closeSidebar();
      $("sidebar-toggle").focus();
    }
  }
});
$("history-search").addEventListener("input", renderHistory);
$("chat-enabled").addEventListener("change", inputMode);
$("queue-only").addEventListener("change", inputMode);
for (const button of document.querySelectorAll("[data-prompt]"))
  button.addEventListener("click", () => {
    $("prompt").value = button.dataset.prompt;
    saveDraft();
    $("prompt").focus();
  });
const themePreference = matchMedia("(prefers-color-scheme: dark)");
function applyTheme(theme) {
  document.documentElement.dataset.theme = theme;
  $("theme-toggle").textContent =
    theme === "dark" ? "☀ Switch to light mode" : "◐ Switch to dark mode";
}
applyTheme(
  localStorage.getItem("alpha-theme") ||
    (themePreference.matches ? "dark" : "light"),
);
$("theme-toggle").addEventListener("click", () => {
  const theme =
    document.documentElement.dataset.theme === "dark" ? "light" : "dark";
  localStorage.setItem("alpha-theme", theme);
  applyTheme(theme);
});
themePreference.addEventListener("change", () => {
  if (!localStorage.getItem("alpha-theme"))
    applyTheme(themePreference.matches ? "dark" : "light");
});
refresh();
