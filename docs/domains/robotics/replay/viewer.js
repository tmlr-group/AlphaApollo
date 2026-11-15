const byId = (id) => document.getElementById(id);
const names = {
  classify_objects_by_language: "按指令分拣物体",
  arrange_largest_number: "排列最大数",
  classify_objects: "物体分类",
  build_tower: "搭塔",
  fold_clothes: "折叠衣物",
};
const cameras = {
  fixed_camera: "外部固定相机",
  left_wrist_camera: "左腕相机",
  right_wrist_camera: "右腕相机",
};
const results = {
  valid_success: "成功",
  valid_failure: "失败",
  invalid: "无效",
};
let catalog,
  episode,
  trace,
  step = 0,
  revision = 0;
const camera = byId("camera"),
  slider = byId("slider"),
  calls = byId("call");
const fmt = (n, digits = 3) => (Number.isFinite(n) ? n.toFixed(digits) : "—");
const title = (row) => names[row.task] || row.task;
const status = (row) => results[row.status] || row.status;
const node = (tag, text, cls) => {
  const el = document.createElement(tag);
  if (text !== undefined) el.textContent = text;
  if (cls) el.className = cls;
  return el;
};
function error(message) {
  byId("error").hidden = !message;
  byId("error").textContent = message;
}
let bundle = null,
  catalogRevision = 0,
  clips = [],
  timer = null,
  selectedCall = -1;
function localFile(path) {
  const file = bundle.get(path);
  if (!file) throw new Error("回放目录缺少 " + path);
  return file;
}
async function json(path) {
  if (bundle) return JSON.parse(await localFile(path).text());
  const response = await fetch(path);
  if (!response.ok) throw new Error(path + " · " + response.status);
  return response.json();
}
const methods = {
  direct: "Direct VLA",
  default: "Ours · Default",
  vla_only: "Ours · VLA-only",
};
const methodOf = (row) => row.method || "direct";
function library() {
  byId("library").replaceChildren();
  const groups = new Map();
  for (const row of catalog.filter(
    (row) => methodOf(row) === byId("method").value,
  )) {
    if (!groups.has(row.task)) groups.set(row.task, []);
    groups.get(row.task).push(row);
  }
  for (const rows of groups.values()) {
    const group = node("section"),
      heading = node("div", undefined, "taskname");
    heading.append(
      node("small", "T" + rows[0].taskIndex),
      node("span", title(rows[0])),
    );
    group.append(heading);
    for (const row of rows) {
      const button = node("button");
      button.dataset.episode = row.id;
      button.append(
        node("span", "G" + row.group + " · Layout " + row.layout),
        node(
          "span",
          status(row),
          row.status === "valid_success" ? "status success" : "status",
        ),
      );
      button.onclick = () => selectEpisode(row, 0, camera.value);
      group.append(button);
    }
    byId("library").append(group);
  }
  byId("counts").textContent =
    groups.size + " 项任务 · " + [...groups.values()].flat().length + " 个回合";
}
function locationForStep() {
  const hash = new URLSearchParams({
    episode: episode.id,
    step: String(step),
    camera: camera.value,
  });
  const call = trace?.segments[selectedCall];
  if (call && call.end < call.start) hash.set("call", String(selectedCall));
  history.replaceState(null, "", "#" + hash);
}
function armState(side, name, current, previous) {
  const box = node("div", undefined, "arm");
  box.append(node("b", name));
  const a = current.arms[side],
    b = previous?.arms[side];
  const pos = a.end_effector_position_m;
  const line = (label, value) => {
    const p = node("p");
    p.append(label + " ", node("code", value));
    box.append(p);
  };
  line("位置 XYZ · m", pos?.map((n) => fmt(n)).join(" / ") || "—");
  if (
    pos &&
    b?.end_effector_position_m &&
    a.end_effector_frame === b.end_effector_frame
  ) {
    const delta = pos.map((x, i) => 1000 * (x - b.end_effector_position_m[i]));
    line("位移 ΔXYZ · mm", delta.map((n) => fmt(n, 1)).join(" / "));
  }
  const opening = a.gripper_opening,
    before = b?.gripper_opening;
  const change =
    Number.isFinite(opening) && Number.isFinite(before) ? opening - before : 0;
  const movement =
    Math.abs(change) < 0.01 ? "" : change > 0 ? " · 张开" : " · 收拢";
  line(
    "夹爪开度",
    (b ? fmt(before, 3) + " → " : "") + fmt(opening, 3) + movement,
  );
  return box;
}
function joints(frame) {
  const table = node("table"),
    head = node("tr");
  for (const label of ["关节", "左指令", "左实测", "右指令", "右实测"])
    head.append(node("th", label));
  table.append(head);
  for (let i = 0; i < 7; i++) {
    const row = node("tr");
    row.append(node("th", i === 6 ? "夹爪" : "J" + (i + 1)));
    for (const [side, offset] of [
      ["left", 0],
      ["right", 7],
    ]) {
      const arm = frame.arms[side];
      row.append(
        node("td", fmt(frame.command?.[offset + i])),
        node(
          "td",
          fmt(i === 6 ? arm.gripper_opening : arm.joint_positions_rad?.[i]),
        ),
      );
    }
    table.append(row);
  }
  byId("jointData").replaceChildren(
    table,
    node("small", "J1–J6 为弧度；夹爪 0 闭合，1 张开。"),
  );
}
function plot() {
  const svg = byId("plot");
  svg.replaceChildren();
  const side = byId("plotArm").value;
  const points = trace.frames.map((f) => f.arms[side].end_effector_position_m);
  const svgItem = (name, attrs) => {
    const el = document.createElementNS("http://www.w3.org/2000/svg", name);
    for (const [key, value] of Object.entries(attrs))
      el.setAttribute(key, value);
    svg.append(el);
  };
  ["#26886c", "#4686c2", "#ba7827"].forEach((color, axis) => {
    const values = points.map((pos) => pos[axis]);
    const low = Math.min(...values),
      range = Math.max(...values) - low || 1;
    svgItem("polyline", {
      fill: "none",
      stroke: color,
      "stroke-width": 1.3,
      points: values
        .map(
          (v, i) =>
            2 +
            (296 * i) / (values.length - 1 || 1) +
            "," +
            (56 - (52 * (v - low)) / range),
        )
        .join(" "),
    });
  });
  svgItem("line", {
    id: "cursor",
    y1: 0,
    y2: 60,
    stroke: "#122c38",
    "stroke-width": 1.7,
  });
  markPlot();
}
function markPlot() {
  const cursor = byId("cursor");
  const x = 2 + (296 * step) / (episode.steps || 1);
  if (cursor) {
    cursor.setAttribute("x1", x);
    cursor.setAttribute("x2", x);
  }
}
function display(index, chosen) {
  step = Math.min(episode.steps, Math.max(0, Math.round(index) || 0));
  markPlot();
  slider.value = step;
  byId("stepLabel").textContent = step + " / " + episode.steps;
  byId("stepTag").textContent = step ? "STEP " + step : "RESET";
  byId("frameTag").textContent = step
    ? "执行后 · 第 " + step + " 步"
    : "初始观测";
  byId("prev").disabled = step === 0;
  byId("next").disabled = step === episode.steps;
  const f = trace.frames[step];
  byId("action").replaceChildren(
    node(
      "div",
      step
        ? { eef_pose: "末端位姿控制", joint_position: "双臂关节位置控制" }[
            f.kind || "joint_position"
          ] || f.kind
        : "初始观测",
      "action-type",
    ),
    armState("left", "左臂", f, trace.frames[step - 1]),
    armState("right", "右臂", f, trace.frames[step - 1]),
  );
  const command = byId("poseCommand");
  command.hidden = !f.arguments;
  if (f.arguments)
    byId("poseData").textContent = JSON.stringify(f.arguments, null, 2);
  if (byId("joints").open) joints(f);
  selectedCall =
    chosen ?? trace.segments.findIndex((s) => step >= s.start && step <= s.end);
  calls.value = String(selectedCall);
  const s = trace.segments[selectedCall];
  byId("instructionLabel").textContent = s?.instruction
    ? "本次策略指令"
    : "任务指令";
  byId("instruction").textContent = s?.instruction || episode.instruction;
  const original = byId("originalInstruction");
  original.hidden = !s?.instruction || s.instruction === episode.instruction;
  original.textContent = original.hidden
    ? ""
    : "任务原文　" + episode.instruction;
  const count = s ? s.end - s.start + 1 : 0;
  byId("callPosition").textContent = s
    ? (s.tool || "VLA") +
      " · 第 " +
      (selectedCall + 1) +
      " 次调用 · " +
      (count ? "步 " + s.start + "–" + s.end : "未推进控制步")
    : "";
  byId("callInfo").textContent = s
    ? (s.tool
        ? s.ok === false
          ? "工具返回错误"
          : s.ok === true
            ? "工具执行完成"
            : "工具记录"
        : "预测 " + s.horizon + " 步") +
      " · 实际执行 " +
      count +
      " 步"
    : step
      ? "当前步没有对应的工具回执。"
      : "执行前的相机画面和实测状态。";
  const receipt = byId("receipt");
  receipt.hidden = !s?.tool;
  receipt.textContent = s?.tool
    ? [
        "调用参数  " + JSON.stringify(s.args),
        "第 " +
          s.end +
          " 步的调用回执  " +
          (s.error || JSON.stringify(s.feedback)),
      ].join("\n")
    : "";
  byId("backCall").disabled = selectedCall < 0;
  byId("nextCall").disabled = selectedCall >= trace.segments.length - 1;
  markTrack();
  if (planner) {
    const turn = s?.turn ?? (selectedCall < 0 ? 0 : turnIndex);
    if (turn !== turnIndex) showTurn(turn);
  }
}
function pause() {
  clearTimeout(timer);
  timer = null;
  byId("play").textContent = "▶ 播放";
  byId("play").setAttribute("aria-label", "播放");
}
function move(index, chosen) {
  display(index, chosen);
  const time = (step + 0.25) / episode.fps;
  for (const v of clips) if (v.readyState >= 1) v.currentTime = time;
}
function seek(index, chosen) {
  if (!trace) return;
  pause();
  move(index, chosen);
  locationForStep();
}
function playback() {
  if (timer !== null) {
    pause();
    locationForStep();
    return;
  }
  if (step === episode.steps) move(0);
  byId("play").textContent = "Ⅱ 暂停";
  byId("play").setAttribute("aria-label", "暂停");
  function tick() {
    if (clips.every((v) => !v.seeking && v.readyState >= 2)) {
      if (step >= episode.steps) {
        pause();
        locationForStep();
        return;
      }
      move(step + 1);
    }
    timer = setTimeout(tick, 1000 / episode.fps / Number(byId("speed").value));
  }
  tick();
}
function setFocus() {
  for (const v of clips)
    v.parentNode.classList.toggle("main", v.dataset.camera === camera.value);
  locationForStep();
}
function clearMedia() {
  pause();
  for (const v of clips)
    if (v.src.startsWith("blob:")) URL.revokeObjectURL(v.src);
  clips = [];
  byId("screens").replaceChildren();
  byId("play").disabled = true;
}
async function loadMedia(token) {
  const sources = byId("sources");
  const links = node("div");
  sources.replaceChildren(
    node("div", episode.episode),
    node(
      "div",
      (episode.episodeSha256 ? "episode.json" : "report.json") +
        " · SHA-256 " +
        (episode.episodeSha256 || episode.reportSha256),
    ),
    links,
  );
  for (const name of episode.cameras) {
    const cell = node("div", undefined, "screen"),
      v = node("video");
    v.dataset.camera = name;
    v.setAttribute("aria-label", cameras[name]);
    v.muted = true;
    v.playsInline = true;
    v.preload = "auto";
    cell.append(v, node("span", cameras[name]));
    byId("screens").append(cell);
    clips.push(v);
  }
  setFocus();
  await Promise.all(
    clips.map(async (v) => {
      const name = v.dataset.camera,
        path = "episodes/" + episode.id + "/" + name + ".mp4";
      let blob;
      if (bundle) blob = localFile(path);
      else {
        const response = await fetch(path);
        if (!response.ok) throw new Error(path + " · " + response.status);
        blob = await response.blob();
      }
      if (token !== revision) return;
      const url = URL.createObjectURL(blob),
        a = node("a", cameras[name] + " MP4");
      a.href = url;
      a.download = episode.id + "-" + name + ".mp4";
      links.append(a);
      await new Promise((resolve, reject) => {
        v.onloadeddata = () => {
          v.onloadeddata = null;
          resolve();
        };
        v.onerror = () => reject(new Error("无法解码 " + cameras[name]));
        v.src = url;
      });
      if (token === revision) v.currentTime = (step + 0.25) / episode.fps;
    }),
  );
  if (token === revision) byId("play").disabled = false;
}
async function selectEpisode(row, index, view, call) {
  const token = ++revision;
  clearMedia();
  trace = null;
  byId("receipt").textContent = "";
  error("");
  byId("task").textContent = "载入回合…";
  try {
    const data = await json("episodes/" + row.id + "/actions.json");
    const plan = row.planner
      ? await json("episodes/" + row.id + "/planner.json")
      : null;
    if (token !== revision) return;
    episode = row;
    trace = data;
    for (const url of imageUrls.values())
      if (url.startsWith("blob:")) URL.revokeObjectURL(url);
    imageUrls = new Map();
    planner = plan;
    turnIndex = -1;
    byId("planner").hidden = !plan;
    renderTrack();
    if (plan) {
      const a = plan.agent || {};
      byId("agentInfo").textContent = [
        a.agent,
        a.model,
        plan.turns.length + " 轮",
        Number.isFinite(a.total_cost_usd)
          ? "$" + a.total_cost_usd.toFixed(2)
          : "",
        Number.isFinite(plan.runtimeSeconds)
          ? Math.round(plan.runtimeSeconds) + " s"
          : "",
      ]
        .filter(Boolean)
        .join(" · ");
      renderTurns();
    }
    byId("task").textContent = title(row);
    const badge = node(
      "strong",
      status(row),
      row.status === "valid_success" ? "success" : "",
    );
    byId("meta").replaceChildren(
      node(
        "span",
        "T" +
          row.taskIndex +
          " / GROUP " +
          row.group +
          " / LAYOUT " +
          row.layout,
      ),
      node("span", methods[methodOf(row)]),
      badge,
    );
    document
      .querySelectorAll("nav button")
      .forEach((b) =>
        b.setAttribute("aria-current", String(b.dataset.episode === row.id)),
      );
    slider.max = row.steps;
    byId("end").textContent = "第 " + row.steps + " 步";
    camera.replaceChildren(
      ...row.cameras.map((c) => new Option(cameras[c] || c, c)),
    );
    camera.value = row.cameras.includes(view) ? view : row.cameras[0];
    calls.replaceChildren(
      new Option("初始观测", "-1"),
      ...data.segments.map(
        (s, i) =>
          new Option(
            "第 " +
              (i + 1) +
              " 次 · " +
              (s.tool || "VLA") +
              (s.end < s.start
                ? " · 步 " + s.end + "（无动作）"
                : " · 步 " + s.start + "–" + s.end),
            String(i),
          ),
      ),
    );
    byId("callCount").textContent = data.segments.length + " 次";
    byId("play").textContent = "▶ 播放";
    byId("play").setAttribute("aria-label", "播放");
    const facts = byId("facts");
    facts.replaceChildren();
    const reasons = {
      task_success: "任务成功",
      native_step_limit: "达到环境步数上限",
      native_terminal: "环境终止",
      incomplete: "记录未完成",
    };
    for (const [label, value] of [
      ["终止原因", reasons[row.reason] || row.reason],
      ["执行步数", row.steps],
      ["三相机观测", data.frames.length + " 组"],
      ["调用记录", data.segments.length + " 次"],
      ...(plan ? [["Planner 轮次", plan.turns.length + " 轮"]] : []),
    ]) {
      const entry = node("div");
      entry.append(node("dt", label), node("dd", String(value)));
      facts.append(entry);
    }
    plot();
    const chosen = data.segments[call];
    display(
      index,
      chosen && chosen.end < chosen.start && chosen.end === index
        ? call
        : undefined,
    );
    await loadMedia(token);
  } catch (e) {
    if (token === revision) error("回合载入失败 · " + e.message);
  }
}
const palette = {
  vla_act: "#2f7d6d",
  move_to: "#3b74b8",
  control_arm: "#8a63b5",
  set_gripper: "#c0782b",
  retreat: "#7a8a3a",
  rotate_wrist: "#b35680",
  inspect_image: "#5b6b70",
  view_env_state: "#5b6b70",
  review_history: "#5b6b70",
};
const toolColor = (tool) => palette[tool] || "#6f7f84";
const roles = {
  system: "系统提示",
  user: "任务输入",
  assistant: "Planner",
  tool: "工具返回",
};
const shortTool = (name) => (name || "").split("__").pop();
let planner = null,
  turnIndex = -1,
  showContext = false,
  imageUrls = new Map();
function renderTrack() {
  const track = byId("track");
  track.replaceChildren();
  track.hidden = !trace.segments.some((s) => s.tool);
  trace.segments.forEach((s, i) => {
    const mark = node("button", undefined, "span");
    const width = s.end - s.start + 1;
    mark.style.left =
      (100 * (width > 0 ? s.start - 1 : s.end)) / episode.steps + "%";
    if (width > 0) mark.style.width = (100 * width) / episode.steps + "%";
    else mark.className = "span tick";
    mark.style.background = toolColor(s.tool);
    mark.title =
      "第 " +
      (i + 1) +
      " 次 · " +
      (s.tool || "VLA") +
      (width > 0 ? " · 步 " + s.start + "–" + s.end : " · 未推进控制步");
    mark.setAttribute("aria-label", mark.title);
    mark.onclick = () => toCall(i);
    track.append(mark);
  });
}
function markTrack() {
  [...byId("track").children].forEach((m, i) =>
    m.classList.toggle("on", i === selectedCall),
  );
}
function imageUrl(id) {
  if (!imageUrls.has(id)) {
    const path = "episodes/" + episode.id + "/" + planner.images[id].src;
    imageUrls.set(id, bundle ? URL.createObjectURL(localFile(path)) : path);
  }
  return imageUrls.get(id);
}
function frameLabel(image) {
  return image.step === undefined
    ? "非录制帧（如局部放大）"
    : "第 " + image.step + " 步 · " + (cameras[image.camera] || image.camera);
}
function thumbs(ids) {
  const box = node("div", undefined, "thumbs");
  for (const id of ids || []) {
    const image = planner.images[id],
      cell = node("figure"),
      open = node("button", undefined, "thumb"),
      img = node("img");
    img.src = imageUrl(id);
    img.alt = frameLabel(image);
    img.loading = "lazy";
    open.append(img);
    open.onclick = () => {
      byId("lightboxImage").src = img.src;
      byId("lightboxCaption").textContent =
        frameLabel(image) + " · SHA-256 " + image.sha256;
      byId("lightbox").showModal();
    };
    const caption = node("figcaption");
    if (image.step === undefined) caption.textContent = frameLabel(image);
    else {
      const jump = node("button", frameLabel(image), "link");
      jump.title = "视频定位到这一步";
      jump.onclick = () => seek(image.step);
      caption.append(jump);
    }
    cell.append(open, caption);
    box.append(cell);
  }
  return box;
}
function longText(text, label) {
  if (text.length <= 360) return node("pre", text, "msg");
  const box = node("details", undefined, "fold");
  box.append(
    node("summary", label + " · " + text.length + " 字符"),
    node("pre", text, "msg"),
  );
  return box;
}
const compact = (value) =>
  Array.isArray(value)
    ? "[" + value.map(compact).join(", ") + "]"
    : value && typeof value === "object"
      ? "{" +
        Object.entries(value)
          .map(([k, v]) => k + ": " + compact(v))
          .join(", ") +
        "}"
      : typeof value === "number" && !Number.isInteger(value)
        ? String(Number(value.toFixed(4)))
        : JSON.stringify(value);
function keyValues(object, highlight) {
  // Arguments the planner sent as unparseable text stay one value.
  if (typeof object !== "object" || Array.isArray(object))
    return node("pre", String(object ?? ""), "msg");
  const list = node("dl", undefined, "kv");
  for (const [key, value] of Object.entries(object || {})) {
    const text = typeof value === "string" ? value : compact(value);
    const entry = node("div", undefined, highlight?.includes(key) ? "hot" : "");
    if (text.length > 28) entry.classList.add("wide");
    entry.append(node("dt", key), node("dd", text));
    list.append(entry);
  }
  return list;
}
const keyFields = [
  "reached",
  "stop_reason",
  "error",
  "position_error_m",
  "simulator_steps_executed",
  "status",
];
function callCard(call) {
  const s = trace.segments[call.segment],
    card = node("article", undefined, "call");
  const head = node("header");
  const chip = node("span", shortTool(call.name), "chip");
  chip.style.background = toolColor(s.tool);
  const where =
    s.end < s.start ? "未推进控制步" : "步 " + s.start + "–" + s.end;
  const jump = node("button", where, "link");
  jump.onclick = () => toCall(call.segment);
  head.append(
    chip,
    jump,
    node(
      "span",
      s.ok === false ? "返回错误" : "执行完成",
      s.ok === false ? "bad" : "good",
    ),
  );
  card.append(head, node("h4", "下发参数"), keyValues(call.args));
  if (s.error) card.append(node("p", s.error, "bad"));
  if (Object.keys(s.feedback || {}).length)
    card.append(node("h4", "环境回执"), keyValues(s.feedback, keyFields));
  const result = planner.messages[call.result];
  if (result) {
    card.append(node("h4", "Planner 收到的结果"));
    if (result.images) card.append(thumbs(result.images));
    if (result.text) card.append(longText(result.text, "返回文本"));
  }
  return card;
}
function turnSummary(turn) {
  return (
    turn.text.split("\n")[0].slice(0, 90) ||
    (turn.calls.length ? "" : planner.finalText.split("\n")[0].slice(0, 90))
  );
}
function renderTurns() {
  const list = byId("turns");
  list.replaceChildren();
  planner.turns.forEach((turn, k) => {
    const item = node("li"),
      button = node("button");
    const top = node("div", undefined, "turnTop");
    top.append(node("b", "#" + (k + 1)));
    for (const call of turn.calls) {
      const chip = node("span", shortTool(call.name), "chip");
      chip.style.background = toolColor(trace.segments[call.segment].tool);
      if (trace.segments[call.segment].ok === false)
        chip.classList.add("failed");
      top.append(chip);
    }
    if (!turn.calls.length) top.append(node("span", "结束", "chip end"));
    const first = trace.segments[turn.calls[0]?.segment];
    const last = trace.segments[turn.calls.at(-1)?.segment];
    if (first)
      top.append(
        node(
          "small",
          last.end < first.start
            ? "步 " + last.end + "（无动作）"
            : "步 " + first.start + "–" + last.end,
        ),
      );
    button.append(top);
    const said = turnSummary(turn);
    if (said) button.append(node("span", said, "said"));
    button.onclick = () => {
      if (turn.calls.length) toCall(turn.calls[0].segment);
      else {
        seek(episode.steps);
        showTurn(k);
      }
    };
    item.append(button);
    list.append(item);
  });
}
function showTurn(k) {
  turnIndex = k;
  const list = byId("turns");
  [...list.children].forEach((li, i) =>
    li.firstChild.setAttribute("aria-current", String(i === k)),
  );
  const current = list.children[k];
  if (current) list.scrollTop = current.offsetTop - list.clientHeight / 3;
  renderTurn();
}
function renderTurn() {
  const view = byId("turnView"),
    turn = planner.turns[turnIndex];
  byId("tabTurn").setAttribute("aria-selected", String(!showContext));
  byId("tabContext").setAttribute("aria-selected", String(showContext));
  view.replaceChildren();
  if (!turn) return;
  const pictures = turn.context.reduce(
    (n, i) => n + (planner.messages[i].images?.length || 0),
    0,
  );
  view.append(
    node(
      "p",
      "第 " +
        (turnIndex + 1) +
        " / " +
        planner.turns.length +
        " 轮 · 生成这一轮时的上下文有 " +
        turn.context.length +
        " 条消息、" +
        pictures +
        " 张图像",
      "muted",
    ),
  );
  if (showContext) return contextView(turn, view);
  if (turnIndex === 0 && planner.initialImages?.length) {
    view.append(node("h4", "回合开始时的观测"), thumbs(planner.initialImages));
  }
  view.append(node("h4", "Planner 输出"));
  view.append(
    turn.text
      ? node("pre", turn.text, "msg say")
      : node("p", "这一轮没有可见文字，只有工具调用。", "muted"),
  );
  if (turn.reasoning) view.append(longText(turn.reasoning, "推理内容"));
  for (const call of turn.calls) view.append(callCard(call));
  if (
    !turn.calls.length &&
    planner.finalText &&
    planner.finalText !== turn.text
  )
    view.append(
      node("h4", "最终答复"),
      node("pre", planner.finalText, "msg say"),
    );
}
function contextView(turn, view) {
  const before = new Set(planner.turns[turnIndex - 1]?.context || []);
  const firstUser = turn.context.find(
    (i) => planner.messages[i].role === "user",
  );
  for (const i of turn.context) {
    const m = planner.messages[i],
      box = node("article", undefined, "ctx " + m.role);
    const head = node("header");
    head.append(node("span", roles[m.role] || m.role, "role"));
    if (!before.has(i) && turnIndex > 0)
      head.append(node("span", "本轮新增", "chip new"));
    for (const call of m.calls || [])
      head.append(node("code", shortTool(call.name)));
    box.append(head);
    if (m.text) box.append(longText(m.text, "文本"));
    if (m.images) box.append(thumbs(m.images));
    if (i === firstUser && planner.initialImages?.length)
      box.append(
        node("small", "回合请求中的初始观测", "muted"),
        thumbs(planner.initialImages),
      );
    view.append(box);
  }
}
byId("tabTurn").onclick = () => {
  showContext = false;
  renderTurn();
};
byId("tabContext").onclick = () => {
  showContext = true;
  renderTurn();
};
camera.onchange = () => {
  if (trace) setFocus();
};
slider.oninput = () => seek(Number(slider.value));
byId("prev").onclick = () => seek(step - 1);
byId("next").onclick = () => seek(step + 1);
byId("jumpEnd").onclick = () => {
  if (trace) seek(episode.steps);
};
byId("plotArm").onchange = () => {
  if (trace) plot();
};
byId("play").onclick = playback;
document.addEventListener("keydown", (e) => {
  if (!trace || e.target.matches("select,input")) return;
  if (["ArrowLeft", "ArrowRight"].includes(e.key)) {
    e.preventDefault();
    seek(step + (e.key === "ArrowLeft" ? -1 : 1));
  }
});
byId("joints").ontoggle = () => {
  if (trace && byId("joints").open) joints(trace.frames[step]);
};
function toCall(i) {
  if (trace && i >= -1 && i < trace.segments.length)
    seek(
      i < 0 ? 0 : Math.min(trace.segments[i].start, trace.segments[i].end),
      i,
    );
}
calls.onchange = () => toCall(Number(calls.value));
byId("backCall").onclick = () => toCall(Number(calls.value) - 1);
byId("nextCall").onclick = () => toCall(Number(calls.value) + 1);
async function loadCatalog() {
  const token = ++catalogRevision;
  try {
    const rows = await json("catalog.json");
    if (token !== catalogRevision) return;
    if (!rows.length) throw new Error("catalog.json 没有回合");
    catalog = rows;
    byId("library").replaceChildren();
    const params = new URLSearchParams(location.hash.slice(1));
    const initial =
      catalog.find((c) => c.id === params.get("episode")) ||
      catalog.find((c) => c.status === "valid_success") ||
      catalog[0];
    const method = byId("method");
    method.replaceChildren(
      ...[...new Set(catalog.map(methodOf))].map(
        (m) => new Option(methods[m] || m, m),
      ),
    );
    method.value = methodOf(initial);
    library();
    method.onchange = () => {
      library();
      const group = catalog.filter((r) => methodOf(r) === method.value);
      selectEpisode(
        group.find(
          (r) => r.task === episode?.task && r.layout === episode?.layout,
        ) || group[0],
        0,
        camera.value,
      );
    };
    await selectEpisode(
      initial,
      Number(params.get("step")),
      params.get("camera"),
      params.has("call") ? Number(params.get("call")) : undefined,
    );
  } catch (e) {
    if (token !== catalogRevision) return;
    error(
      "无法打开回放包，请先运行 prepare.py 并通过 HTTP 打开输出目录。 " +
        e.message,
    );
  }
}
window.addEventListener("hashchange", () => {
  if (!catalog) return;
  const p = new URLSearchParams(location.hash.slice(1));
  const row = catalog.find((r) => r.id === p.get("episode"));
  if (!row) return;
  byId("method").value = methodOf(row);
  library();
  selectEpisode(
    row,
    Number(p.get("step")),
    p.get("camera"),
    p.has("call") ? Number(p.get("call")) : undefined,
  );
});
byId("openBundle").onclick = () => byId("files").click();
byId("files").onchange = async (event) => {
  const files = Array.from(event.target.files);
  if (!files.length) return;
  const entries = new Map(
    files.map((f) => [f.webkitRelativePath.split("/").slice(1).join("/"), f]),
  );
  if (!entries.has("catalog.json")) {
    error("请选择含 catalog.json 和 episodes 的已导出回放目录。");
    return;
  }
  bundle = entries;
  ++revision;
  clearMedia();
  await loadCatalog();
};
if (location.protocol === "file:") {
  byId("task").textContent = "选择已导出的回放目录";
  byId("instruction").textContent =
    "点击右上角「打开回放目录」，选择包含 catalog.json 的文件夹。";
} else {
  loadCatalog();
}
