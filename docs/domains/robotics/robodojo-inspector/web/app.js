/* AlphaApollo Robotics · RoboDojo Harness Inspector Frontend */
(() => {
  "use strict";

  const CAMERAS = ["head", "left_wrist", "right_wrist"];
  const TOOL_COLORS = {
    observe: "#2dd4bf",
    locate: "#38bdf8",
    move: "#60a5fa",
    move_precision: "#818cf8",
    grasp: "#34d399",
    release: "#94a3b8",
    wait: "#fbbf24",
    finish: "#a78bfa",
    vla_act: "#22d3ee",
    pick_and_place: "#14b8a6",
    bash: "#f472b6",
    run_python: "#ec4899",
    read: "#fb923c",
    edit: "#facc15",
    write: "#c084fc",
    text_only: "#f87171",
  };

  const state = {
    catalog: null,
    batchIndex: 0,
    epFilter: "all",
    episode: null,
    turnIndex: 0,
    stepIndex: 0,
    camMode: "live", // "live" | "planner_in"
    showOverlay: true,
    activeTab: "turn",
    ctxSubtab: "task",
    wideInspector: false,
    ctxMarkdownMode: true,
    msgFilter: "all", // "all" | "recent5" | "images" | "warn"
    msgSearch: "",
    msgForceExpand: null, // null | true | false
    playing: false,
    playLoopTurn: false,
    playLoopRange: null, // { start, end } | null
    fps: 16,
    playTimer: null,
    playWaitingForImages: false,
    playLastAdvanceTs: 0,
    imageCache: new Map(), // `${epId}:${hash}:${fmt}` -> HTMLImageElement
    inFlightImages: new Set(),
    lastRenderedImg: { head: null, left_wrist: null, right_wrist: null },
    turnContextCache: new Map(), // `${epId}:${turn}` -> payload
    lightboxCam: null,
    // 3D camera orbit state
    view3d: {
      yaw: -0.68,
      pitch: 0.56,
      zoom: 1.05,
      panX: 0,
      panY: 0,
      dragging: false,
      lastX: 0,
      lastY: 0,
    },
  };

  const $ = (id) => document.getElementById(id);

  function esc(val) {
    return String(val ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function fmtNum(v, digits = 3) {
    return typeof v === "number" && Number.isFinite(v) ? v.toFixed(digits) : "—";
  }

  function copyText(text, btn) {
    const markCopied = () => {
      if (!btn) return;
      const prev = btn.textContent;
      btn.textContent = "Copied ✓";
      setTimeout(() => {
        btn.textContent = prev;
      }, 1400);
    };
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(text).then(markCopied).catch(() => fallbackCopy(text, markCopied));
    } else {
      fallbackCopy(text, markCopied);
    }
  }

  function fallbackCopy(text, onDone) {
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.style.position = "fixed";
    ta.style.opacity = "0";
    document.body.appendChild(ta);
    ta.select();
    try {
      document.execCommand("copy");
      onDone();
    } catch (_) {
      // ignore clipboard errors
    }
    document.body.removeChild(ta);
  }

  // ---------- XSS-Safe Lightweight Markdown Renderer ----------
  function renderInlineMd(escapedLine) {
    const codes = [];
    let s = escapedLine.replace(/`([^`]+)`/g, (_, inner) => {
      const idx = codes.length;
      codes.push(`<code>${inner}</code>`);
      return `\u0000CODE${idx}\u0000`;
    });
    s = s.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
    s = s.replace(/(^|[^*])\*([^*\n]+)\*(?!\*)/g, "$1<em>$2</em>");
    s = s.replace(/\u0000CODE(\d+)\u0000/g, (_, idx) => codes[Number(idx)] || "");
    return s;
  }

  function renderMarkdown(rawText) {
    const text = String(rawText ?? "").replace(/\r\n/g, "\n");
    if (!text.trim()) return `<div class="muted-note">No content</div>`;
    const lines = text.split("\n");
    const out = [];
    let i = 0;

    const isTableSep = (line) =>
      /^\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)+\|?\s*$/.test(line);
    const splitTableRow = (line) => {
      let s = line.trim();
      if (s.startsWith("|")) s = s.slice(1);
      if (s.endsWith("|")) s = s.slice(0, -1);
      return s.split("|").map((cell) => renderInlineMd(esc(cell.trim())));
    };

    while (i < lines.length) {
      const line = lines[i];

      // Fenced code block
      const fence = line.match(/^\s*```([A-Za-z0-9_-]*)\s*$/);
      if (fence) {
        const lang = esc(fence[1] || "");
        const codeLines = [];
        i += 1;
        while (i < lines.length && !/^\s*```\s*$/.test(lines[i])) {
          codeLines.push(lines[i]);
          i += 1;
        }
        if (i < lines.length) i += 1;
        out.push(`<pre class="md-pre"><code data-lang="${lang}">${esc(codeLines.join("\n"))}</code></pre>`);
        continue;
      }

      // Blank line
      if (!line.trim()) {
        i += 1;
        continue;
      }

      // Horizontal rule
      if (/^\s*(?:---+|\*\*\*+|___+)\s*$/.test(line)) {
        out.push(`<hr class="md-hr" />`);
        i += 1;
        continue;
      }

      // Headings
      const hMatch = line.match(/^\s*(#{1,4})\s+(.+?)\s*#*$/);
      if (hMatch) {
        const lvl = hMatch[1].length;
        out.push(`<h${lvl}>${renderInlineMd(esc(hMatch[2]))}</h${lvl}>`);
        i += 1;
        continue;
      }

      // Markdown table
      if (line.includes("|") && i + 1 < lines.length && isTableSep(lines[i + 1])) {
        const headers = splitTableRow(line);
        i += 2;
        const bodyRows = [];
        while (i < lines.length && lines[i].trim() && lines[i].includes("|")) {
          bodyRows.push(splitTableRow(lines[i]));
          i += 1;
        }
        const thHtml = headers.map((c) => `<th>${c}</th>`).join("");
        const trHtml = bodyRows
          .map((row) => `<tr>${row.map((c) => `<td>${c}</td>`).join("")}</tr>`)
          .join("");
        out.push(
          `<div class="md-table-wrap"><table class="md-table"><thead><tr>${thHtml}</tr></thead><tbody>${trHtml}</tbody></table></div>`
        );
        continue;
      }

      // Blockquote
      if (/^\s*>\s?/.test(line)) {
        const qLines = [];
        while (i < lines.length && /^\s*>\s?/.test(lines[i])) {
          qLines.push(renderInlineMd(esc(lines[i].replace(/^\s*>\s?/, ""))));
          i += 1;
        }
        out.push(`<blockquote class="md-quote">${qLines.join("<br />")}</blockquote>`);
        continue;
      }

      // Unordered list
      if (/^\s*[-*+]\s+/.test(line)) {
        const items = [];
        while (i < lines.length && /^\s*[-*+]\s+/.test(lines[i])) {
          items.push(`<li>${renderInlineMd(esc(lines[i].replace(/^\s*[-*+]\s+/, "")))}</li>`);
          i += 1;
        }
        out.push(`<ul>${items.join("")}</ul>`);
        continue;
      }

      // Ordered list
      if (/^\s*\d+\.\s+/.test(line)) {
        const items = [];
        while (i < lines.length && /^\s*\d+\.\s+/.test(lines[i])) {
          items.push(`<li>${renderInlineMd(esc(lines[i].replace(/^\s*\d+\.\s+/, "")))}</li>`);
          i += 1;
        }
        out.push(`<ol>${items.join("")}</ol>`);
        continue;
      }

      // Paragraph (collect contiguous plain lines)
      const pLines = [];
      while (
        i < lines.length &&
        lines[i].trim() &&
        !/^\s*```/.test(lines[i]) &&
        !/^\s*#{1,4}\s+/.test(lines[i]) &&
        !/^\s*[-*+]\s+/.test(lines[i]) &&
        !/^\s*\d+\.\s+/.test(lines[i]) &&
        !/^\s*>\s?/.test(lines[i]) &&
        !/^\s*(?:---+|\*\*\*+|___+)\s*$/.test(lines[i]) &&
        !(lines[i].includes("|") && i + 1 < lines.length && isTableSep(lines[i + 1]))
      ) {
        pLines.push(renderInlineMd(esc(lines[i])));
        i += 1;
      }
      if (pLines.length) {
        out.push(`<p>${pLines.join("<br />")}</p>`);
      } else {
        i += 1;
      }
    }
    return `<div class="md-view">${out.join("")}</div>`;
  }

  // ---------- 3D Math & Camera Projection ----------
  function worldToCameraOpenCV(ptWorld, T) {
    // T is 4x4 camera_to_world: p_cam = R^T * (p_world - t)
    const dx = ptWorld[0] - T[0][3];
    const dy = ptWorld[1] - T[1][3];
    const dz = ptWorld[2] - T[2][3];
    return [
      T[0][0] * dx + T[1][0] * dy + T[2][0] * dz,
      T[0][1] * dx + T[1][1] * dy + T[2][1] * dz,
      T[0][2] * dx + T[1][2] * dy + T[2][2] * dz,
    ];
  }

  function projectWorldToPixel(ptWorld, camCalib) {
    if (!ptWorld || !camCalib || !camCalib.K || !camCalib.T) return null;
    const pc = worldToCameraOpenCV(ptWorld, camCalib.T);
    if (pc[2] <= 0.02) return null;
    const K = camCalib.K;
    const u = (K[0][0] * pc[0]) / pc[2] + K[0][2];
    const v = (K[1][1] * pc[1]) / pc[2] + K[1][2];
    if (!Number.isFinite(u) || !Number.isFinite(v)) return null;
    return [u, v];
  }

  function computeEpipolarPolyline(px1, cam1Calib, cam2Calib) {
    if (!px1 || !cam1Calib || !cam2Calib) return [];
    const K1 = cam1Calib.K;
    const T1 = cam1Calib.T;
    const rx = (px1[0] - K1[0][2]) / K1[0][0];
    const ry = (px1[1] - K1[1][2]) / K1[1][1];
    // World ray dir = R1 * [rx, ry, 1]
    const dirW = [
      T1[0][0] * rx + T1[0][1] * ry + T1[0][2],
      T1[1][0] * rx + T1[1][1] * ry + T1[1][2],
      T1[2][0] * rx + T1[2][1] * ry + T1[2][2],
    ];
    const origW = [T1[0][3], T1[1][3], T1[2][3]];
    const pts = [];
    for (let d = 0.08; d <= 1.45; d += 0.025) {
      const pw = [origW[0] + d * dirW[0], origW[1] + d * dirW[1], origW[2] + d * dirW[2]];
      const uv = projectWorldToPixel(pw, cam2Calib);
      if (uv && uv[0] >= -40 && uv[0] <= 680 && uv[1] >= -40 && uv[1] <= 520) {
        pts.push(uv);
      }
    }
    return pts;
  }

  // ---------- Image Loader ----------
  function getArtifactImage(epId, hash, fmt = "jpeg") {
    if (!epId || !hash) return null;
    const key = `${epId}:${hash}:${fmt}`;
    if (state.imageCache.has(key)) {
      const cached = state.imageCache.get(key);
      // Touch LRU order
      state.imageCache.delete(key);
      state.imageCache.set(key, cached);
      return cached;
    }
    if (state.imageCache.size >= 900) {
      const oldest = state.imageCache.keys().next().value;
      state.imageCache.delete(oldest);
    }
    const img = new Image();
    img.decoding = "async";
    img._failed = false;
    state.inFlightImages.add(key);
    const onDone = (failed) => {
      state.inFlightImages.delete(key);
      if (failed) img._failed = true;
      renderCameras();
      if (state.lightboxCam) renderLightbox();
      maybeAdvancePlayback();
    };
    img.onload = () => onDone(false);
    img.onerror = () => onDone(true);
    const fmtParam = fmt === "jpeg" ? "&fmt=jpeg" : "";
    img.src = `/api/artifact?id=${encodeURIComponent(epId)}&hash=${encodeURIComponent(hash)}${fmtParam}`;
    state.imageCache.set(key, img);
    return img;
  }

  function preloadStepNeighborhood(centerStep) {
    const ep = state.episode;
    if (!ep) return;
    const maxInFlight = 9;
    for (let offset = 1; offset <= 6; offset++) {
      if (state.inFlightImages.size >= maxInFlight) break;
      const s = ep.steps[centerStep + offset];
      if (!s) break;
      for (const cam of CAMERAS) {
        if (state.inFlightImages.size >= maxInFlight) break;
        const h = s.views[cam];
        if (!h) continue;
        const key = `${ep.id}:${h}:jpeg`;
        if (!state.imageCache.has(key)) {
          getArtifactImage(ep.id, h, "jpeg");
        }
      }
    }
  }

  // ---------- Catalog & Episode Loading ----------
  async function loadCatalog(selectEpId = null) {
    const resp = await fetch("/api/catalog");
    const data = await resp.json();
    state.catalog = data;
    renderBatchSelect();
    renderEpisodeList();

    if (selectEpId) {
      await loadEpisode(selectEpId);
      return;
    }
    const urlParams = new URLSearchParams(location.search);
    const urlEp = urlParams.get("ep");
    if (urlEp) {
      await loadEpisode(urlEp);
      return;
    }
    const firstBatch = data.batches[0];
    if (firstBatch && firstBatch.episodes.length > 0) {
      await loadEpisode(firstBatch.episodes[0].id);
    }
  }

  function renderBatchSelect() {
    const sel = $("batch-select");
    const batches = (state.catalog && state.catalog.batches) || [];
    sel.innerHTML = batches
      .map(
        (b, i) =>
          `<option value="${i}" ${i === state.batchIndex ? "selected" : ""}>${esc(b.name)} (${b.episode_count})</option>`
      )
      .join("");
    updateBatchSummary();
  }

  function updateBatchSummary() {
    const batches = (state.catalog && state.catalog.batches) || [];
    const b = batches[state.batchIndex];
    const box = $("batch-summary");
    if (!b) {
      box.innerHTML = "";
      return;
    }
    const credText = typeof b.total_credits === "number" ? b.total_credits.toFixed(1) : "—";
    box.innerHTML = `
      <div><b>${b.success_count}/${b.episode_count}</b><span>Succeeded</span></div>
      <div><b>${b.mean_score !== null ? b.mean_score.toFixed(3) : "—"}</b><span>Mean score</span></div>
      <div><b>${credText}</b><span>Total credits</span></div>
    `;
  }

  function classifyEpFailure(ep) {
    if (ep.outcome === "task_success" || ep.score === 1.0) return "success";
    const tr = String(ep.terminal_reason || "");
    if (tr.includes("step_limit")) return "step_limit";
    if (tr.includes("driver_stop") || tr.includes("completed")) return "early_stop";
    return "other_fail";
  }

  function renderEpisodeList() {
    const listEl = $("episode-list");
    const batches = (state.catalog && state.catalog.batches) || [];
    const batch = batches[state.batchIndex];
    if (!batch) {
      listEl.innerHTML = `<div class="empty-hint">No trajectories found. Enter a directory path above to load.</div>`;
      return;
    }
    const filtered = batch.episodes.filter((ep) => {
      if (state.epFilter === "all") return true;
      return classifyEpFailure(ep) === state.epFilter;
    });

    if (!filtered.length) {
      listEl.innerHTML = `<div class="empty-hint">No episodes match the current filter</div>`;
      return;
    }

    listEl.innerHTML = filtered
      .map((ep) => {
        const sc = typeof ep.score === "number" ? ep.score : null;
        const scCls = sc === 1 ? "ok" : sc && sc > 0 ? "part" : "zero";
        const activeCls = state.episode && state.episode.id === ep.id ? "active" : "";
        const termShort = (ep.terminal_reason || ep.outcome || "")
          .replace("driver_stop:completed", "Early stop (no finish)")
          .replace("native_step_limit", "Step limit")
          .replace("task_success", "Succeeded");
        return `
          <div class="ep-item ${activeCls}" data-ep-id="${esc(ep.id)}">
            <div class="ep-item-top">
              <span>${esc(ep.name)}</span>
              <span class="ep-score-pill ${scCls}">${sc !== null ? sc.toFixed(2) : "—"}</span>
            </div>
            <div class="ep-item-sub">
              <span>${esc(termShort)}</span>
              <span class="mono">${ep.turns ?? "?"} turns · ${ep.policy_steps ?? "?"} steps</span>
            </div>
          </div>
        `;
      })
      .join("");

    listEl.querySelectorAll(".ep-item").forEach((el) => {
      el.addEventListener("click", () => loadEpisode(el.dataset.epId));
    });
  }

  async function loadEpisode(epId) {
    stopPlayback();
    $("ep-title").textContent = "Loading episode…";
    const resp = await fetch(`/api/episode?id=${encodeURIComponent(epId)}`);
    const data = await resp.json();
    if (!resp.ok || data.error) {
      $("ep-title").textContent = `Load failed: ${data.error || resp.status}`;
      return;
    }
    state.episode = data;
    state.lastRenderedImg = { head: null, left_wrist: null, right_wrist: null };
    state.turnIndex = 0;
    state.stepIndex = data.turns.length > 0 ? data.turns[0].step_after : 0;

    // Sync URL without reload
    const url = new URL(location.href);
    url.searchParams.set("ep", epId);
    history.replaceState(null, "", url);

    // Ensure sidebar switches to matching batch if needed
    if (state.catalog) {
      const bIdx = state.catalog.batches.findIndex((b) => b.episodes.some((e) => e.id === epId));
      if (bIdx >= 0 && bIdx !== state.batchIndex) {
        state.batchIndex = bIdx;
        renderBatchSelect();
      }
    }
    renderEpisodeList();
    renderEpisodeHeader();
    renderTurnTape();
    renderStreamList();
    renderDiagnosticsTab();
    renderContextTab();

    const slider = $("step-slider");
    slider.max = Math.max(0, data.steps.length - 1);
    selectTurn(0, "end");
  }

  // ---------- Selection & Synchronization ----------
  function selectTurn(turnIdx, stepAnchor = "end") {
    const ep = state.episode;
    if (!ep || !ep.turns.length) return;
    const clamped = Math.max(0, Math.min(turnIdx, ep.turns.length - 1));
    state.turnIndex = clamped;
    const turn = ep.turns[clamped];
    if (stepAnchor === "start") {
      state.stepIndex = turn.step_before;
    } else if (stepAnchor === "end") {
      state.stepIndex = turn.step_after;
    }
    updateAllViews();
  }

  function selectStep(stepIdx) {
    const ep = state.episode;
    if (!ep || !ep.steps.length) return;
    const clamped = Math.max(0, Math.min(stepIdx, ep.steps.length - 1));
    state.stepIndex = clamped;
    const stepObj = ep.steps[clamped];
    if (typeof stepObj.turn_index === "number" && stepObj.turn_index !== state.turnIndex) {
      // Only switch turn if step falls outside current turn's [step_before, step_after]
      const curT = ep.turns[state.turnIndex];
      if (!curT || clamped < curT.step_before || clamped > curT.step_after) {
        state.turnIndex = stepObj.turn_index;
      }
    }
    updateAllViews();
  }

  function getActiveSubAction(turn, stepIdx, ep) {
    const subs = turn?.program?.sub_actions;
    if (!Array.isArray(subs) || !subs.length) return null;
    const stepObj = ep?.steps?.[stepIdx];
    if (
      stepObj &&
      stepIdx > turn.step_before &&
      stepIdx <= turn.step_after &&
      typeof stepObj.sub_action_index === "number" &&
      subs[stepObj.sub_action_index]
    ) {
      return subs[stepObj.sub_action_index];
    }
    for (let i = subs.length - 1; i >= 0; i--) {
      if (stepIdx >= subs[i].step_before && stepIdx <= subs[i].step_after) {
        return subs[i];
      }
    }
    return stepIdx <= turn.step_before ? subs[0] : subs[subs.length - 1];
  }

  function updateAllViews() {
    const ep = state.episode;
    if (!ep) return;
    $("step-slider").value = state.stepIndex;
    const curTurn = ep.turns[state.turnIndex];
    const toolLabel = curTurn ? curTurn.primary_tool : "—";
    const activeSub = curTurn ? getActiveSubAction(curTurn, state.stepIndex, ep) : null;
    const subNote = activeSub
      ? ` · Sub-action #${activeSub.sub_index + 1}/${curTurn.program.sub_actions.length} ${activeSub.tool}`
      : "";
    $("step-readout").textContent =
      `Step ${state.stepIndex} / ${ep.steps.length - 1} · Turn ${state.turnIndex}/${ep.turns.length - 1} (${toolLabel}${subNote})`;

    // Highlight active turn in tape & stream
    document.querySelectorAll(".tape-cell").forEach((el, i) => {
      el.classList.toggle("active", i === state.turnIndex);
    });
    document.querySelectorAll(".stream-row").forEach((el) => {
      const idx = Number(el.dataset.turn);
      el.classList.toggle("active", idx === state.turnIndex);
    });

    renderCameras();
    preloadStepNeighborhood(state.stepIndex);
    render3DWorkspace();
    renderArmTelemetry();
    renderTurnInspector();
    if (state.activeTab === "context" && state.ctxSubtab === "messages") {
      renderContextTab();
    }
    if (state.lightboxCam) renderLightbox();
  }

  // ---------- Header & Turn Tape ----------
  function renderEpisodeHeader() {
    const ep = state.episode;
    const m = ep.meta;
    $("ep-title").textContent = ep.name;

    const outBadge = $("ep-outcome-badge");
    const isOk = m.outcome === "task_success" || m.native_score === 1.0;
    const isStep = String(m.terminal_reason).includes("step_limit");
    outBadge.textContent = `${m.outcome || "done"} (${m.terminal_reason || "—"})`;
    outBadge.className = `outcome-badge ${isOk ? "ok" : isStep ? "warn" : "fail"}`;

    const sc = typeof m.native_score === "number" ? m.native_score.toFixed(2) : "—";
    $("ep-score-badge").textContent = `Score ${sc}`;

    const u = m.usage_totals || {};
    const cachePct = u.cache_hit_ratio ? `${(u.cache_hit_ratio * 100).toFixed(1)}%` : "—";
    const totM = u.totalTokens ? `${(u.totalTokens / 1e6).toFixed(2)}M` : "—";
    const pm = ep.diagnostics && ep.diagnostics.program_metrics;
    let progKpis = "";
    if (pm && pm.has_programs) {
      const s1aPct =
        typeof pm.s1a?.call_share === "number"
          ? `${(pm.s1a.call_share * 100).toFixed(0)}% (${pm.s1a.program_n}/${pm.s1a.n})`
          : `${pm.s1a?.program_n || 0}/${pm.s1a?.n || 0}`;
      progKpis += `<span title="S-1a: Share of physical actions executed via program relay (bash/run_python)">Prog S-1a<b>${esc(s1aPct)}</b></span>`;
      if (typeof pm.s3?.mean_actions === "number") {
        progKpis += `<span title="S-3: Mean relayed actions per robot-acting program call">S-3<b>${pm.s3.mean_actions.toFixed(2)}</b></span>`;
      }
      if (typeof pm.m5t?.mean_turns === "number") {
        progKpis += `<span title="M-5t: Mean model turns per successful rigid-body transport">M-5t<b>${pm.m5t.mean_turns.toFixed(2)}t</b></span>`;
      }
    }
    $("ep-kpis").innerHTML = `
      <span>Model<b>${esc(m.model || "—")}</b></span>
      <span>Agent<b>${esc(m.agent)}</b></span>
      <span>Turns<b>${m.turn_count}</b></span>
      <span>Steps<b>${m.policy_steps}/${m.max_episode_steps}</b></span>
      ${progKpis}
      <span>Wall<b>${m.wall_s !== null ? m.wall_s + "s" : "—"}</b></span>
      <span>Tokens<b>${totM} (cache ${cachePct})</b></span>
      <span>Credits<b>${u.est_credits || "—"} ($${u.cost_usd ? u.cost_usd.toFixed(2) : "—"})</b></span>
    `;
  }

  function getTurnColor(t) {
    const tool = t.primary_tool;
    if (tool === "move") {
      const prof = (t.tool_calls[0] && t.tool_calls[0].args && t.tool_calls[0].args.profile) || "approach";
      return prof === "precision" ? TOOL_COLORS.move_precision : TOOL_COLORS.move;
    }
    return TOOL_COLORS[tool] || "#64748b";
  }

  function isTurnWarn(t) {
    if (t.primary_tool === "text_only") return true;
    const rc = t.receipt || {};
    if (rc.error) return true;
    if (rc.stop_reason === "unreachable" || rc.stop_reason === "stalled") return true;
    if (t.primary_tool === "locate") {
      if (rc.valid === false || rc.outline_error) return true;
      if (
        t.locate_overlay &&
        (t.locate_overlay.valid === false || t.locate_overlay.outline_error)
      ) {
        return true;
      }
    }
    if (rc.arms && Object.values(rc.arms).some((a) => a && a.slip_suspected === true)) {
      return true;
    }
    if (t.primary_tool === "grasp") {
      const arms = rc.arms || {};
      if (Object.values(arms).some((a) => a && a.contact === false)) return true;
    }
    if (t.program) {
      const sh = t.program.shell || {};
      const rl = t.program.relay || {};
      if (sh.runner_error || sh.traceback || t.program.tool_error) return true;
      if (sh.exit_class === "nonzero" || sh.exit_class === "no_exit_code") return true;
      if (rl.consistent === false) return true;
      if (rl.refused && Object.keys(rl.refused).length > 0) return true;
      if (rl.primary_outcome && !["completed", "ended_episode"].includes(rl.primary_outcome)) {
        return true;
      }
      if (Array.isArray(t.program.sub_actions) && t.program.sub_actions.some((s) => s.warn)) {
        return true;
      }
    }
    return false;
  }

  function renderTurnTape() {
    const ep = state.episode;
    const tape = $("turn-tape");
    tape.innerHTML = ep.turns
      .map((t) => {
        const bg = getTurnColor(t);
        const warn = isTurnWarn(t) ? "warn" : "";
        const subs = t.program?.sub_actions || [];
        const hasSubs = subs.length > 0 ? "has-subactions" : "";
        const sum = t.tool_calls[0] ? t.tool_calls[0].summary : "Text-only output (no tool call)";
        let sr = t.receipt && t.receipt.stop_reason ? ` → ${t.receipt.stop_reason}` : "";
        if (t.program) {
          const out = t.program.relay?.primary_outcome || t.program.shell?.exit_class || "";
          const subTools = subs.map((s) => s.tool).join("→");
          sr = subs.length
            ? ` · relayed ${subs.length} actions [${subTools}] (${out})`
            : out
            ? ` (${out})`
            : "";
        }
        return `<div class="tape-cell ${warn} ${hasSubs}" data-turn="${t.index}" style="background:${bg}" title="Turn ${t.index} [Step ${t.step_before}→${t.step_after}]: ${esc(sum)}${esc(sr)}"></div>`;
      })
      .join("");
    tape.querySelectorAll(".tape-cell").forEach((el) => {
      el.addEventListener("click", () => selectTurn(Number(el.dataset.turn), "end"));
    });

    // Update legend with any extra tools used in this episode + 6-trigger warning tooltip
    const legendEl = $("tl-legend");
    if (legendEl) {
      const baseItems = [
        { cls: "observe", label: "observe" },
        { cls: "locate", label: "locate" },
        { cls: "move", label: "move(approach)" },
        { cls: "move-prec", label: "move(precision)" },
        { cls: "grasp", label: "grasp" },
        { cls: "release", label: "release" },
      ];
      const baseSet = new Set(["observe", "locate", "move", "grasp", "release"]);
      const extraOrder = ["wait", "finish", "vla_act", "bash", "run_python", "read", "edit", "write", "text_only"];
      const usedTools = new Set(ep.turns.map((t) => t.primary_tool));
      const extras = extraOrder.filter((n) => usedTools.has(n));
      for (const n of usedTools) {
        if (!baseSet.has(n) && !extras.includes(n)) extras.push(n);
      }
      const extraHtml = extras
        .map((n) => {
          const color = TOOL_COLORS[n] || "#64748b";
          return `<span><i class="dot" style="background:${color}"></i>${esc(n)}</span>`;
        })
        .join("");
      const warnHtml = `
        <span class="legend-warn-wrap" tabindex="0">
          <i class="dot error"></i>Anomaly / Stop ⓘ
          <div class="legend-warn-tip">
            <b>Red-Dot Anomaly Triggers (6 types)</b>
            <ul>
              <li><code>text_only</code>: plain-text output without a tool call (ends episode immediately)</li>
              <li><code>receipt.error</code>: tool execution or validation error (e.g., stale image / invalid args)</li>
              <li><code>move unreachable / stalled</code>: motion target unreachable or stalled</li>
              <li><code>locate valid=false</code>: stereo triangulation reprojection error exceeded (&gt; 3.0 px)</li>
              <li><code>grasp contact=false / slip</code>: empty grasp (≤ 4.0 mm) or suspected slip</li>
              <li><code>bash program / relay fault</code>: sandbox error, non-zero exit, relay refusal, or failed sub-action</li>
            </ul>
          </div>
        </span>
      `;
      legendEl.innerHTML =
        baseItems.map((it) => `<span><i class="dot ${it.cls}"></i>${it.label}</span>`).join("") +
        extraHtml +
        warnHtml;
    }
  }

  // ---------- Multi-Camera Canvas Renderer ----------
  function drawCrosshair(ctx, u, v, color, label, style = "cross") {
    ctx.save();
    ctx.strokeStyle = color;
    ctx.fillStyle = color;
    ctx.lineWidth = 2.2;
    if (style === "cross") {
      ctx.beginPath();
      ctx.arc(u, v, 8, 0, Math.PI * 2);
      ctx.moveTo(u - 14, v);
      ctx.lineTo(u + 14, v);
      ctx.moveTo(u, v - 14);
      ctx.lineTo(u, v + 14);
      ctx.stroke();
    } else if (style === "diamond") {
      ctx.beginPath();
      ctx.moveTo(u, v - 10);
      ctx.lineTo(u + 10, v);
      ctx.lineTo(u, v + 10);
      ctx.lineTo(u - 10, v);
      ctx.closePath();
      ctx.stroke();
    } else if (style === "target") {
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.arc(u, v, 10, 0, Math.PI * 2);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.beginPath();
      ctx.arc(u, v, 3, 0, Math.PI * 2);
      ctx.fill();
    }
    if (label) {
      ctx.font = "bold 12px ui-monospace, monospace";
      const w = ctx.measureText(label).width + 8;
      const bx = Math.min(636 - w, Math.max(4, u + 10));
      const by = Math.max(16, v - 8);
      ctx.fillStyle = "rgba(8, 12, 20, 0.84)";
      ctx.fillRect(bx, by - 13, w, 17);
      ctx.fillStyle = color;
      ctx.fillText(label, bx + 4, by - 1);
    }
    ctx.restore();
  }

  function renderSingleCameraCanvas(canvas, cam, { lossless = false } = {}) {
    const ctx = canvas.getContext("2d");
    const ep = state.episode;
    ctx.clearRect(0, 0, 640, 480);
    if (!ep) return;

    const turn = ep.turns[state.turnIndex];
    let stepForCam = state.stepIndex;
    let hash = null;
    let isStale = false;
    const isReturned = turn && turn.returned_cameras.includes(cam);

    if (state.camMode === "planner_in" && turn) {
      const pv = turn.planner_input_views[cam];
      stepForCam = pv.step;
      hash = pv.hash;
      isStale = pv.is_stale;
    } else {
      const st = ep.steps[state.stepIndex] || ep.steps[0];
      hash = st.views[cam];
    }

    const camStepObj = ep.steps[stepForCam] || ep.steps[0];
    const camCalib = camStepObj.cameras ? camStepObj.cameras[cam] : null;

    // Update camera box border & badges
    const box = document.querySelector(`.cam-box[data-cam="${cam}"]`);
    const badgeEl = $(`badge-${cam}`);
    if (box && badgeEl) {
      box.classList.toggle("stale", state.camMode === "planner_in" && isStale);
      box.classList.toggle("returned", state.camMode === "live" && Boolean(isReturned));
      const tags = [`<span class="mini-tag">@step ${stepForCam}</span>`];
      if (state.camMode === "planner_in") {
        tags.push(
          isStale
            ? `<span class="mini-tag stale" title="This wrist frame is from earlier step ${stepForCam}, behind current turn decision step ${turn.step_before}">STALE</span>`
            : `<span class="mini-tag fresh">Fresh</span>`
        );
      } else if (isReturned) {
        tags.push(`<span class="mini-tag fresh">Returned</span>`);
      }
      badgeEl.innerHTML = tags.join("");
    }

    const fmt = lossless ? "png" : "jpeg";
    const img = getArtifactImage(ep.id, hash, fmt);
    const ready = Boolean(img && img.complete && img.naturalWidth > 0);
    if (ready) {
      ctx.drawImage(img, 0, 0, 640, 480);
      if (!lossless) state.lastRenderedImg[cam] = img;
    } else if (hash && state.lastRenderedImg[cam]) {
      // Keep previous frame visible while the next frame loads to avoid black flicker
      ctx.drawImage(state.lastRenderedImg[cam], 0, 0, 640, 480);
      ctx.save();
      ctx.fillStyle = "rgba(15, 23, 42, 0.72)";
      ctx.fillRect(542, 8, 90, 22);
      ctx.fillStyle = "#cbd5e1";
      ctx.font = "11px sans-serif";
      ctx.fillText("Loading…", 560, 23);
      ctx.restore();
    } else {
      ctx.fillStyle = "#090d16";
      ctx.fillRect(0, 0, 640, 480);
      ctx.fillStyle = "#64748b";
      ctx.font = "14px sans-serif";
      ctx.fillText(hash ? "Loading camera image…" : "No image for this view", 240, 240);
    }

    if (!state.showOverlay || !turn) return;

    // 1. Locate marks & epipolar geometry (supports single-pair & v1.2.4 multi-pair + relayed locate)
    const activeSub = getActiveSubAction(turn, state.stepIndex, ep);
    const loc =
      state.camMode === "planner_in"
        ? turn.planner_locate_seen
        : (activeSub && activeSub.locate_overlay) || turn.locate_overlay;
    if (loc && Array.isArray(loc.points)) {
      const locStepObj = ep.steps[loc.step] || camStepObj;
      const pairs =
        Array.isArray(loc.pairs) && loc.pairs.length
          ? loc.pairs
          : [
              {
                pair_index: 0,
                marks: loc.points,
                valid: loc.valid,
                point_3d: loc.point_3d,
                suggestion: loc.suggestion,
              },
            ];

      pairs.forEach((pair, pIdx) => {
        const pMarks = Array.isArray(pair.marks) ? pair.marks : [];
        if (pMarks.length === 2 && pMarks[1].camera === cam && locStepObj.cameras) {
          const c1 = locStepObj.cameras[pMarks[0].camera];
          const c2 = locStepObj.cameras[cam];
          const epi = computeEpipolarPolyline([pMarks[0].x, pMarks[0].y], c1, c2);
          if (epi.length >= 2) {
            ctx.save();
            ctx.strokeStyle = "rgba(56, 189, 248, 0.72)";
            ctx.lineWidth = 1.6;
            ctx.setLineDash([6, 4]);
            ctx.beginPath();
            epi.forEach(([u, v], i) => (i === 0 ? ctx.moveTo(u, v) : ctx.lineTo(u, v)));
            ctx.stroke();
            ctx.restore();
          }
        }

        pMarks.forEach((pt, mIdx) => {
          if (pt.camera === cam) {
            const tagPrefix = pairs.length > 1 ? `P${pIdx + 1}.${mIdx + 1}` : `mark#${mIdx + 1}`;
            drawCrosshair(
              ctx,
              pt.x,
              pt.y,
              mIdx === 0 ? "#38bdf8" : "#fb923c",
              `${tagPrefix} (${pt.x},${pt.y})`,
              "cross"
            );
          }
        });

        if (pair.suggestion && pair.suggestion.camera === cam) {
          drawCrosshair(
            ctx,
            pair.suggestion.x,
            pair.suggestion.y,
            "#fbbf24",
            `Epipolar hint (${pair.suggestion.x},${pair.suggestion.y})`,
            "diamond"
          );
        }
        if (pair.valid && Array.isArray(pair.point_3d) && camCalib) {
          const uv = projectWorldToPixel(pair.point_3d, camCalib);
          if (uv) {
            const pTag = pairs.length > 1 ? `3D#${pIdx + 1}` : "3D";
            drawCrosshair(
              ctx,
              uv[0],
              uv[1],
              "#34d399",
              `${pTag} [${pair.point_3d.map((x) => x.toFixed(2)).join(",")}]`,
              "target"
            );
          }
        }
      });

      if (loc.outline && Array.isArray(loc.outline.center) && camCalib) {
        const uvC = projectWorldToPixel(loc.outline.center, camCalib);
        if (uvC) {
          drawCrosshair(
            ctx,
            uvC[0],
            uvC[1],
            "#a78bfa",
            `Center [${loc.outline.center.map((x) => x.toFixed(2)).join(",")}]`,
            "diamond"
          );
        }
      }
    }

    // 2. Project active move target poses & current turn grasp-site trail onto cameras
    if (camCalib && state.camMode === "live") {
      if (turn.primary_tool === "move" && turn.tool_calls[0]) {
        const tgts = turn.tool_calls[0].args.targets || [];
        for (const t of tgts) {
          const arm = t.arm;
          const color = arm === "left" ? "#38bdf8" : "#fb923c";
          ctx.save();
          ctx.strokeStyle = color;
          ctx.lineWidth = 2;
          ctx.beginPath();
          let started = false;
          for (let s = turn.step_before; s <= turn.step_after; s++) {
            const sp = ep.steps[s]?.arms?.[arm]?.site_pos;
            const uv = projectWorldToPixel(sp, camCalib);
            if (uv) {
              if (!started) {
                ctx.moveTo(uv[0], uv[1]);
                started = true;
              } else {
                ctx.lineTo(uv[0], uv[1]);
              }
            }
          }
          ctx.stroke();
          ctx.restore();

          if (Array.isArray(t.pose) && t.pose.length >= 3) {
            const uvGoal = projectWorldToPixel(t.pose.slice(0, 3), camCalib);
            if (uvGoal) {
              drawCrosshair(
                ctx,
                uvGoal[0],
                uvGoal[1],
                "#fbbf24",
                `Target(${arm[0].toUpperCase()})`,
                "target"
              );
            }
          }
        }
      } else if (turn.program && Array.isArray(turn.program.sub_actions) && turn.program.sub_actions.length) {
        const subs = turn.program.sub_actions;
        const usedArms = new Set();
        subs.forEach((sub) => {
          if (sub.tool === "move") {
            (sub.args?.targets || []).forEach((tg) => tg?.arm && usedArms.add(tg.arm));
          } else if (sub.tool === "grasp" || sub.tool === "release") {
            (sub.args?.arms || []).forEach((a) => a && usedArms.add(a));
          }
        });
        for (const arm of usedArms) {
          const baseCol = arm === "left" ? "rgba(56, 189, 248, 0.45)" : "rgba(251, 146, 60, 0.45)";
          const boldCol = arm === "left" ? "#38bdf8" : "#fb923c";
          // Full program turn trail
          ctx.save();
          ctx.strokeStyle = baseCol;
          ctx.lineWidth = 1.6;
          ctx.setLineDash([4, 3]);
          ctx.beginPath();
          let started = false;
          for (let s = turn.step_before; s <= turn.step_after; s++) {
            const sp = ep.steps[s]?.arms?.[arm]?.site_pos;
            const uv = projectWorldToPixel(sp, camCalib);
            if (uv) {
              if (!started) {
                ctx.moveTo(uv[0], uv[1]);
                started = true;
              } else {
                ctx.lineTo(uv[0], uv[1]);
              }
            }
          }
          ctx.stroke();
          ctx.restore();

          // Highlight active sub-action segment
          if (activeSub && activeSub.step_after > activeSub.step_before) {
            ctx.save();
            ctx.strokeStyle = boldCol;
            ctx.lineWidth = 2.5;
            ctx.beginPath();
            let segStart = false;
            for (let s = activeSub.step_before; s <= activeSub.step_after; s++) {
              const sp = ep.steps[s]?.arms?.[arm]?.site_pos;
              const uv = projectWorldToPixel(sp, camCalib);
              if (uv) {
                if (!segStart) {
                  ctx.moveTo(uv[0], uv[1]);
                  segStart = true;
                } else {
                  ctx.lineTo(uv[0], uv[1]);
                }
              }
            }
            ctx.stroke();
            ctx.restore();
          }
        }

        subs.forEach((sub) => {
          if (sub.tool !== "move") return;
          const isCurSub = activeSub && activeSub.sub_index === sub.sub_index;
          for (const tg of sub.args?.targets || []) {
            if (Array.isArray(tg.pose) && tg.pose.length >= 3) {
              const uvGoal = projectWorldToPixel(tg.pose.slice(0, 3), camCalib);
              if (uvGoal) {
                drawCrosshair(
                  ctx,
                  uvGoal[0],
                  uvGoal[1],
                  isCurSub ? "#fbbf24" : "rgba(251, 191, 36, 0.55)",
                  isCurSub ? `#${sub.sub_index + 1}(${(tg.arm || "?")[0].toUpperCase()})` : `#${sub.sub_index + 1}`,
                  "target"
                );
              }
            }
          }
        });
      }

      // Live grasp site dot for both arms (visible primarily in head camera)
      if (cam === "head") {
        for (const arm of ["left", "right"]) {
          const sp = camStepObj.arms?.[arm]?.site_pos;
          const uv = projectWorldToPixel(sp, camCalib);
          if (uv) {
            ctx.save();
            ctx.fillStyle = arm === "left" ? "#38bdf8" : "#fb923c";
            ctx.beginPath();
            ctx.arc(uv[0], uv[1], 4.5, 0, Math.PI * 2);
            ctx.fill();
            ctx.strokeStyle = "#080c14";
            ctx.lineWidth = 1.5;
            ctx.stroke();
            ctx.restore();
          }
        }
      }
    }
  }

  function renderCameras() {
    for (const cam of CAMERAS) {
      const canvas = $(`canvas-${cam}`);
      if (canvas) renderSingleCameraCanvas(canvas, cam);
    }
    $("cam-mode-desc").textContent =
      state.camMode === "planner_in"
        ? "Actual input images in the Planner context for this turn (amber = stale frame)"
        : "Live simulation frames · hover for pixel coords, click to zoom";
  }

  function renderLightbox() {
    if (!state.lightboxCam) return;
    $("lightbox-title").textContent = `${state.lightboxCam} · Step ${state.stepIndex} (Turn ${state.turnIndex})`;
    renderSingleCameraCanvas($("lightbox-canvas"), state.lightboxCam, { lossless: true });
  }

  // ---------- 3D Dual-Arm Kinematic & Workspace Renderer ----------
  function project3DCanvas(pt, width, height) {
    // Center around [0, -0.10, 0.85]
    const cx = pt[0] - 0.0;
    const cy = pt[1] - -0.1;
    const cz = pt[2] - 0.85;
    const { yaw, pitch, zoom, panX, panY } = state.view3d;

    const cosY = Math.cos(yaw);
    const sinY = Math.sin(yaw);
    const x1 = cx * cosY - cy * sinY;
    const y1 = cx * sinY + cy * cosY;
    const z1 = cz;

    const cosP = Math.cos(pitch);
    const sinP = Math.sin(pitch);
    const x2 = x1;
    const y2 = y1 * sinP - z1 * cosP;
    const depth = y1 * cosP + z1 * sinP + 2.2;

    const scale = 390 * zoom * (1.8 / Math.max(0.45, depth));
    return [width * 0.5 + panX + x2 * scale, height * 0.56 + panY + y2 * scale, depth];
  }

  function drawLine3D(ctx, p1, p2, w, h, color, lineWidth = 1, dash = []) {
    const a = project3DCanvas(p1, w, h);
    const b = project3DCanvas(p2, w, h);
    ctx.save();
    ctx.strokeStyle = color;
    ctx.lineWidth = lineWidth;
    if (dash.length) ctx.setLineDash(dash);
    ctx.beginPath();
    ctx.moveTo(a[0], a[1]);
    ctx.lineTo(b[0], b[1]);
    ctx.stroke();
    ctx.restore();
  }

  function render3DWorkspace() {
    const canvas = $("canvas-3d");
    const ctx = canvas.getContext("2d");
    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);

    const ep = state.episode;
    if (!ep) return;

    const tableZ = 0.765;
    // 1. Table surface polygon & 10cm grid
    const corners = [
      [-0.48, -0.46, tableZ],
      [0.48, -0.46, tableZ],
      [0.48, 0.36, tableZ],
      [-0.48, 0.36, tableZ],
    ];
    ctx.save();
    ctx.fillStyle = "rgba(30, 41, 59, 0.42)";
    ctx.beginPath();
    corners.forEach((c, i) => {
      const uv = project3DCanvas(c, w, h);
      i === 0 ? ctx.moveTo(uv[0], uv[1]) : ctx.lineTo(uv[0], uv[1]);
    });
    ctx.closePath();
    ctx.fill();
    ctx.restore();

    for (let x = -0.4; x <= 0.401; x += 0.1) {
      const isMid = Math.abs(x) < 1e-4;
      drawLine3D(
        ctx,
        [x, -0.46, tableZ],
        [x, 0.36, tableZ],
        w,
        h,
        isMid ? "rgba(251, 191, 36, 0.32)" : "rgba(148, 163, 184, 0.13)",
        isMid ? 1.5 : 1,
        isMid ? [4, 4] : []
      );
    }
    for (let y = -0.4; y <= 0.301; y += 0.1) {
      drawLine3D(ctx, [-0.48, y, tableZ], [0.48, y, tableZ], w, h, "rgba(148, 163, 184, 0.13)", 1);
    }

    // World axes triad at [0, 0, 0.765]
    drawLine3D(ctx, [0, 0, tableZ], [0.08, 0, tableZ], w, h, "#ef4444", 2);
    drawLine3D(ctx, [0, 0, tableZ], [0, 0.08, tableZ], w, h, "#22c55e", 2);
    drawLine3D(ctx, [0, 0, tableZ], [0, 0, tableZ + 0.08], w, h, "#3b82f6", 2);

    // 2. Full-episode subtle grasp-site trails up to current step
    for (const [arm, color] of [
      ["left", "rgba(56, 189, 248, 0.25)"],
      ["right", "rgba(251, 146, 60, 0.25)"],
    ]) {
      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = 1.3;
      ctx.beginPath();
      let started = false;
      for (let s = 0; s <= state.stepIndex; s += 2) {
        const sp = ep.steps[s]?.arms?.[arm]?.site_pos;
        if (!sp) continue;
        const uv = project3DCanvas(sp, w, h);
        if (!started) {
          ctx.moveTo(uv[0], uv[1]);
          started = true;
        } else {
          ctx.lineTo(uv[0], uv[1]);
        }
      }
      ctx.stroke();
      ctx.restore();
    }

    // 3. Locate 3D points measured up to current turn
    for (const lp of ep.locate_points_3d || []) {
      if (lp.turn_index > state.turnIndex) continue;
      const isCurrent = lp.turn_index === state.turnIndex;
      const uv = project3DCanvas(lp.point, w, h);
      drawLine3D(ctx, [lp.point[0], lp.point[1], tableZ], lp.point, w, h, "rgba(52, 211, 153, 0.35)", 1, [2, 2]);
      ctx.save();
      ctx.fillStyle = isCurrent ? "#34d399" : "rgba(52, 211, 153, 0.55)";
      ctx.beginPath();
      ctx.arc(uv[0], uv[1], isCurrent ? 5.5 : 3.5, 0, Math.PI * 2);
      ctx.fill();
      if (isCurrent) {
        ctx.font = "bold 11px ui-monospace, monospace";
        ctx.fillText(`locate T${lp.turn_index}`, uv[0] + 7, uv[1] - 4);
      }
      ctx.restore();
    }

    // 4. Current turn active path & target pose
    const turn = ep.turns[state.turnIndex];
    if (turn && turn.primary_tool === "move" && turn.tool_calls[0]) {
      const tgts = turn.tool_calls[0].args.targets || [];
      for (const t of tgts) {
        const arm = t.arm;
        const boldColor = arm === "left" ? "#38bdf8" : "#fb923c";
        ctx.save();
        ctx.strokeStyle = boldColor;
        ctx.lineWidth = 3;
        ctx.beginPath();
        let started = false;
        for (let s = turn.step_before; s <= Math.min(state.stepIndex, turn.step_after); s++) {
          const sp = ep.steps[s]?.arms?.[arm]?.site_pos;
          if (!sp) continue;
          const uv = project3DCanvas(sp, w, h);
          if (!started) {
            ctx.moveTo(uv[0], uv[1]);
            started = true;
          } else {
            ctx.lineTo(uv[0], uv[1]);
          }
        }
        ctx.stroke();
        ctx.restore();

        if (Array.isArray(t.pose) && t.pose.length >= 3) {
          const goal = t.pose.slice(0, 3);
          const curSp = ep.steps[state.stepIndex]?.arms?.[arm]?.site_pos;
          if (curSp) {
            drawLine3D(ctx, curSp, goal, w, h, "rgba(251, 191, 36, 0.7)", 1.5, [4, 3]);
          }
          const uvG = project3DCanvas(goal, w, h);
          ctx.save();
          ctx.strokeStyle = "#fbbf24";
          ctx.lineWidth = 2;
          ctx.beginPath();
          ctx.arc(uvG[0], uvG[1], 6.5, 0, Math.PI * 2);
          ctx.stroke();
          ctx.restore();
        }
      }
    } else if (turn && turn.program && Array.isArray(turn.program.sub_actions) && turn.program.sub_actions.length) {
      const subs = turn.program.sub_actions;
      const activeSub = getActiveSubAction(turn, state.stepIndex, ep);
      for (const [arm, boldColor] of [
        ["left", "#38bdf8"],
        ["right", "#fb923c"],
      ]) {
        ctx.save();
        ctx.strokeStyle = boldColor;
        ctx.lineWidth = 2.8;
        ctx.beginPath();
        let started = false;
        for (let s = turn.step_before; s <= Math.min(state.stepIndex, turn.step_after); s++) {
          const sp = ep.steps[s]?.arms?.[arm]?.site_pos;
          if (!sp) continue;
          const uv = project3DCanvas(sp, w, h);
          if (!started) {
            ctx.moveTo(uv[0], uv[1]);
            started = true;
          } else {
            ctx.lineTo(uv[0], uv[1]);
          }
        }
        ctx.stroke();
        ctx.restore();
      }
      subs.forEach((sub) => {
        if (sub.tool !== "move") return;
        const isCur = activeSub && activeSub.sub_index === sub.sub_index;
        for (const tg of sub.args?.targets || []) {
          if (!Array.isArray(tg.pose) || tg.pose.length < 3) continue;
          const goal = tg.pose.slice(0, 3);
          if (isCur) {
            const curSp = ep.steps[state.stepIndex]?.arms?.[tg.arm]?.site_pos;
            if (curSp) {
              drawLine3D(ctx, curSp, goal, w, h, "rgba(251, 191, 36, 0.75)", 1.5, [4, 3]);
            }
          }
          const uvG = project3DCanvas(goal, w, h);
          ctx.save();
          ctx.strokeStyle = isCur ? "#fbbf24" : "rgba(251, 191, 36, 0.45)";
          ctx.lineWidth = isCur ? 2.2 : 1.4;
          ctx.beginPath();
          ctx.arc(uvG[0], uvG[1], isCur ? 6.5 : 4.2, 0, Math.PI * 2);
          ctx.stroke();
          ctx.restore();
        }
      });
    }

    // 5. Dual-arm multi-link 3D skeleton at current step
    const stepObj = ep.steps[state.stepIndex] || ep.steps[0];
    for (const [arm, color] of [
      ["left", "#38bdf8"],
      ["right", "#fb923c"],
    ]) {
      const links = stepObj.skeleton?.[arm];
      const sitePos = stepObj.arms?.[arm]?.site_pos;
      if (Array.isArray(links) && links.length >= 7) {
        // Chain base_link (0) .. link6 (6)
        ctx.save();
        ctx.strokeStyle = color;
        ctx.lineWidth = 4;
        ctx.lineCap = "round";
        ctx.lineJoin = "round";
        ctx.beginPath();
        for (let i = 0; i <= 6; i++) {
          const uv = project3DCanvas(links[i], w, h);
          i === 0 ? ctx.moveTo(uv[0], uv[1]) : ctx.lineTo(uv[0], uv[1]);
        }
        ctx.stroke();

        // Joint spheres
        for (let i = 0; i <= 6; i++) {
          const uv = project3DCanvas(links[i], w, h);
          ctx.fillStyle = i === 0 ? "#e2e8f0" : color;
          ctx.beginPath();
          ctx.arc(uv[0], uv[1], i === 0 ? 5 : 3.2, 0, Math.PI * 2);
          ctx.fill();
        }

        // Fingers (link7, link8) + grasp site
        if (links[7] && links[8]) {
          drawLine3D(ctx, links[6], links[7], w, h, "#e2e8f0", 2.2);
          drawLine3D(ctx, links[6], links[8], w, h, "#e2e8f0", 2.2);
        }
        ctx.restore();
      }
      if (sitePos) {
        const uvS = project3DCanvas(sitePos, w, h);
        drawLine3D(ctx, [sitePos[0], sitePos[1], tableZ], sitePos, w, h, "rgba(148, 163, 184, 0.25)", 1, [2, 2]);
        ctx.save();
        ctx.fillStyle = "#ffffff";
        ctx.strokeStyle = color;
        ctx.lineWidth = 2.5;
        ctx.beginPath();
        ctx.arc(uvS[0], uvS[1], 5, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
        ctx.restore();
      }
    }
  }

  // ---------- Arm Telemetry Cards ----------
  function renderArmTelemetry() {
    const ep = state.episode;
    if (!ep) return;
    const stepObj = ep.steps[state.stepIndex] || ep.steps[0];
    const turn = ep.turns[state.turnIndex];
    const activeSub = turn ? getActiveSubAction(turn, state.stepIndex, ep) : null;
    const rcArms =
      (activeSub && activeSub.result && activeSub.result.arms) ||
      (turn && turn.receipt && turn.receipt.arms) ||
      {};

    $("step-score-pill").textContent = `Step Native Score: ${(stepObj.score ?? 0).toFixed(2)}`;

    $("arm-cards").innerHTML = ["left", "right"]
      .map((arm) => {
        const a = stepObj.arms?.[arm] || {};
        const ra = rcArms[arm] || {};
        const sp = a.site_pos ? a.site_pos.map((v) => v.toFixed(3)).join(", ") : "—";
        const op = typeof a.opening_m === "number" ? a.opening_m : 0.088;
        const pct = Math.min(100, Math.max(0, (op / 0.088) * 100));

        let extraBadges = "";
        if (typeof ra.pose_reached === "boolean") {
          extraBadges += `<span class="mini-tag ${ra.pose_reached ? "fresh" : "stale"}">${ra.pose_reached ? "Reached" : "Not reached"}</span> `;
        }
        if (typeof ra.contact === "boolean") {
          extraBadges += `<span class="mini-tag ${ra.contact ? "fresh" : "stale"}">contact=${ra.contact}</span> `;
        }
        if (ra.slip_suspected === true) {
          extraBadges += `<span class="mini-tag stale" title="gripwatch: gripper opening dropped after grasp or slip suspected">⚠ Slip suspected</span>`;
        }
        const errParts = [];
        if (ra.position_error_m !== undefined) {
          errParts.push(
            `Δpos=${(ra.position_error_m * 1000).toFixed(1)} mm · Δori=${fmtNum(ra.orientation_error_rad, 3)} rad`
          );
        }
        if (typeof ra.opening_change_since_grasp_m === "number") {
          errParts.push(`Δgrip=${(ra.opening_change_since_grasp_m * 1000).toFixed(1)} mm`);
        }
        if (Array.isArray(ra.position_residual_m) && ra.position_residual_m.length === 3) {
          errParts.push(
            `resid=[${ra.position_residual_m.map((v) => (Number(v) * 1000).toFixed(0)).join(",")}] mm`
          );
        }
        const errLine = errParts.length ? `<div>${esc(errParts.join(" · "))}</div>` : "";

        return `
          <div class="arm-card">
            <div class="arm-card-head">
              <span class="arm-name ${arm}">${arm.toUpperCase()} ARM</span>
              <span>${extraBadges}</span>
            </div>
            <div class="arm-kv">
              <div>Grasp site (xyz): [${sp}] m</div>
              ${errLine}
            </div>
            <div class="grip-meter" title="Red vertical marker indicates the 4mm (0.004m) contact threshold">
              <div class="grip-fill" style="width:${pct.toFixed(1)}%"></div>
              <div class="grip-thresh"></div>
            </div>
            <div class="grip-caption">
              <span>Closed 0mm (4mm thresh)</span>
              <span>Opening: ${(op * 1000).toFixed(1)} mm</span>
              <span>Open 88mm</span>
            </div>
          </div>
        `;
      })
      .join("");
  }

  // ---------- Structured Tool Call & Receipt Renderers ----------
  function vecDistCm(a, b) {
    if (!Array.isArray(a) || !Array.isArray(b) || a.length < 3 || b.length < 3) return null;
    const dx = Number(b[0]) - Number(a[0]);
    const dy = Number(b[1]) - Number(a[1]);
    const dz = Number(b[2]) - Number(a[2]);
    return Math.sqrt(dx * dx + dy * dy + dz * dz) * 100.0;
  }

  function fmtXYZ(p) {
    if (!Array.isArray(p) || p.length < 3) return "—";
    return `[${p.slice(0, 3).map((v) => fmtNum(Number(v), 3)).join(", ")}]`;
  }

  function fmtRPY(p) {
    if (!Array.isArray(p) || p.length < 6) return "";
    return `[${p.slice(3, 6).map((v) => fmtNum(Number(v), 2)).join(", ")}]`;
  }

  function stopReasonBadge(sr) {
    if (!sr) return "";
    const cls =
      sr === "reached" || sr === "completed"
        ? "ok"
        : sr === "max_steps"
        ? "warn"
        : sr === "unreachable" || sr === "stalled"
        ? "bad"
        : "";
    return `<span class="badge ${cls}">stop: ${esc(sr)}</span>`;
  }

  function renderRawDetails(label, contentText) {
    const encoded = esc(contentText);
    return `
      <details class="raw-json-details">
        <summary>
          <span>▸ ${esc(label)}</span>
          <button type="button" class="copy-json-btn">Copy</button>
        </summary>
        <pre class="code-box">${encoded}</pre>
      </details>
    `;
  }

  function renderStructuredFooter(t, rc) {
    const parts = [];
    parts.push(`Steps: ${t.steps_used} (${t.step_before}→${t.step_after})`);
    if (rc.steps_remaining !== undefined) parts.push(`Remaining steps: ${rc.steps_remaining}`);
    if (rc.seconds_remaining !== undefined) parts.push(`Remaining wall: ${rc.seconds_remaining}s`);
    if (t.returned_cameras && t.returned_cameras.length) {
      parts.push(`Returned cameras: ${t.returned_cameras.join(", ")}`);
    }
    return `<div class="struct-footer">${parts.map((p) => `<span>${esc(p)}</span>`).join(" · ")}</div>`;
  }

  function renderStructuredCard(tc, t, ep, isPrimary) {
    const name = tc.name || "unknown";
    const args = tc.args && typeof tc.args === "object" ? tc.args : {};
    const rc = isPrimary ? t.receipt || {} : {};
    const dotColor = TOOL_COLORS[name] || "#64748b";
    const errCallout =
      isPrimary && rc.error
        ? `<div class="struct-callout bad"><b>Execution error: </b>${esc(rc.error)}</div>`
        : "";

    if (name === "move") {
      const prof = args.profile || "approach";
      const profCls = prof === "precision" ? "indigo" : "info";
      const tgts = Array.isArray(args.targets) ? args.targets : [];
      const startStep = ep.steps[t.step_before] || {};
      const endStep = ep.steps[t.step_after] || {};
      const rcArms = rc.arms || {};

      const armBoxes = tgts
        .map((tgt) => {
          const arm = tgt.arm || "?";
          const armCls = arm === "left" ? "info" : arm === "right" ? "orange" : "";
          const armLabel = arm === "left" ? "LEFT ARM" : arm === "right" ? "RIGHT ARM" : arm;
          const startPos = startStep.arms?.[arm]?.site_pos || null;
          const endPos = endStep.arms?.[arm]?.site_pos || null;
          const pose = Array.isArray(tgt.pose) ? tgt.pose : null;
          const distGoalCm = vecDistCm(startPos, pose);
          const distActualCm = vecDistCm(startPos, endPos);
          const ra = rcArms[arm] || {};
          const reachedBadge =
            typeof ra.pose_reached === "boolean"
              ? `<span class="badge ${ra.pose_reached ? "ok" : "warn"}">${ra.pose_reached ? "✓ Reached" : "✗ Not reached"}</span>`
              : "";
          const slipBadge =
            ra.slip_suspected === true
              ? `<span class="badge bad" title="gripwatch: gripper opening narrowed unexpectedly after grasp">⚠ slip_suspected</span>`
              : "";
          const errPos =
            typeof ra.position_error_m === "number"
              ? `${(ra.position_error_m * 1000).toFixed(1)} mm`
              : "—";
          const errOri =
            typeof ra.orientation_error_rad === "number"
              ? `${ra.orientation_error_rad.toFixed(3)} rad`
              : "—";
          const residStr =
            Array.isArray(ra.position_residual_m) && ra.position_residual_m.length === 3
              ? `[${ra.position_residual_m.map((v) => (Number(v) * 1000).toFixed(0)).join(", ")}] mm`
              : "";
          const gripDeltaStr =
            typeof ra.opening_change_since_grasp_m === "number"
              ? `${(ra.opening_change_since_grasp_m * 1000).toFixed(1)} mm`
              : "";
          const rpyStr = fmtRPY(pose);
          return `
            <div class="arm-move-box">
              <div class="arm-move-head">
                <span class="badge ${armCls}">${esc(armLabel)}</span>
                <div style="display:flex;gap:5px;flex-wrap:wrap">
                  ${distGoalCm !== null ? `<span class="badge">Target dist ${distGoalCm.toFixed(1)} cm</span>` : ""}
                  ${distActualCm !== null ? `<span class="badge">Moved ${distActualCm.toFixed(1)} cm</span>` : ""}
                  ${reachedBadge}
                  ${slipBadge}
                </div>
              </div>
              <div class="pose-flow">
                <span>Start XYZ ${esc(fmtXYZ(startPos))}</span>
                <span class="pose-arrow">→</span>
                <span>Target XYZ ${esc(fmtXYZ(pose))}</span>
                ${rpyStr ? `<span class="muted-note">RPY ${esc(rpyStr)} rad</span>` : ""}
              </div>
              <div class="pose-flow" style="margin-bottom:0">
                <span>Error Δpos: <b>${errPos}</b></span>
                <span>·</span>
                <span>Δori: <b>${errOri}</b></span>
                ${residStr ? `<span>·</span><span>Resid: ${esc(residStr)}</span>` : ""}
                ${
                  typeof ra.opening_m === "number"
                    ? `<span>·</span><span>Gripper: ${(ra.opening_m * 1000).toFixed(1)} mm</span>`
                    : ""
                }
                ${gripDeltaStr ? `<span>·</span><span>Δpost-grasp: ${esc(gripDeltaStr)}</span>` : ""}
              </div>
            </div>
          `;
        })
        .join("");

      return `
        <div class="struct-card">
          <div class="struct-card-head">
            <span class="struct-tool-tag"><i class="dot" style="background:${prof === "precision" ? TOOL_COLORS.move_precision : TOOL_COLORS.move}"></i>move</span>
            <div style="display:flex;gap:5px;flex-wrap:wrap">
              <span class="badge ${profCls}">profile: ${esc(prof)}</span>
              ${stopReasonBadge(rc.stop_reason)}
            </div>
          </div>
          ${errCallout}
          ${armBoxes || `<div class="muted-note">No targets field</div>`}
          ${isPrimary ? renderStructuredFooter(t, rc) : ""}
        </div>
      `;
    }

    if (name === "locate") {
      const pts = Array.isArray(args.points) ? args.points : [];
      const multiPairs = Array.isArray(rc.points) ? rc.points : null;
      const hasValid = multiPairs
        ? multiPairs.length > 0
        : typeof rc.valid === "boolean";
      const overallValid = multiPairs
        ? multiPairs.every((p) => p && p.valid === true)
        : Boolean(rc.valid);
      const validBadge = hasValid
        ? `<span class="badge ${overallValid ? "ok" : "bad"}">${
            overallValid
              ? `✓ valid (${multiPairs ? `${multiPairs.length} pairs ok` : "triangulated"})`
              : "✗ invalid (triangulation failed)"
          }</span>`
        : "";
      const reproj = rc.reprojection_error_px;
      let reprojText = "—";
      let reprojCls = "";
      if (Array.isArray(reproj) && reproj.length) {
        const mx = Math.max(...reproj.map((x) => Number(x) || 0));
        reprojText = `[${reproj.map((x) => fmtNum(Number(x), 1)).join(", ")}] px (max ${mx.toFixed(1)} / ≤3.0 px)`;
        reprojCls = mx <= 3.0 ? "ok" : "bad";
      } else if (typeof reproj === "number") {
        reprojText = `${reproj.toFixed(1)} px (limit ≤3.0 px)`;
        reprojCls = reproj <= 3.0 ? "ok" : "bad";
      }

      const ptsHtml = pts
        .map(
          (p, i) =>
            `<span class="badge ${i % 2 === 0 ? "info" : "orange"}">${esc(p.camera || "?")} (${esc(p.x)}, ${esc(p.y)})</span>`
        )
        .join(" ");

      let resultBlock = "";
      if (multiPairs) {
        const pairLines = multiPairs
          .map((pr, idxP) => {
            if (pr && pr.valid && Array.isArray(pr.point)) {
              return `<div><b>Pair #${idxP + 1}: </b><span class="mono">[${pr.point.map((x) => fmtNum(Number(x), 4)).join(", ")}] m</span></div>`;
            }
            return `<div><b>Pair #${idxP + 1} failed: </b>${esc(pr?.reason || "invalid")}</div>`;
          })
          .join("");
        let outLine = "";
        if (rc.outline && Array.isArray(rc.outline.center)) {
          const yawVal =
            typeof rc.outline.long_axis_yaw === "number"
              ? rc.outline.long_axis_yaw
              : rc.outline.yaw_rad;
          const dimParts = [];
          if (typeof yawVal === "number") dimParts.push(`long_axis_yaw=${yawVal.toFixed(2)} rad`);
          if (typeof rc.outline.length_m === "number") {
            dimParts.push(`length=${(rc.outline.length_m * 100).toFixed(1)} cm`);
          }
          if (typeof rc.outline.width_m === "number") {
            dimParts.push(`width=${(rc.outline.width_m * 100).toFixed(1)} cm`);
          }
          outLine = `<div style="margin-top:4px"><b>Outline geometry: </b><span class="mono">[${rc.outline.center.map((x) => fmtNum(Number(x), 4)).join(", ")}] m${dimParts.length ? " · " + dimParts.join(" · ") : ""}</span></div>`;
        }
        const outErrLine = rc.outline_error
          ? `<div style="margin-top:4px;color:#fcd34d"><b>Outline error (outline_error): </b>${esc(rc.outline_error)}</div>`
          : "";
        const boxCls = !overallValid ? "bad" : rc.outline_error ? "warn" : "ok";
        resultBlock = `<div class="struct-callout ${boxCls}">${pairLines}${outLine}${outErrLine}</div>`;
      } else if (rc.valid && Array.isArray(rc.point) && rc.point.length === 3) {
        resultBlock = `
          <div class="struct-callout ok">
            <b>Triangulated 3D world coords: </b> <span class="mono">[${rc.point.map((x) => fmtNum(Number(x), 4)).join(", ")}] m</span>
          </div>
        `;
      } else if (hasValid && !rc.valid) {
        const sug =
          rc.suggestion && typeof rc.suggestion === "object"
            ? `<div style="margin-top:4px"><b>Epipolar correction hint: </b><span class="mono">${esc(rc.suggestion.camera || "?")} (${esc(rc.suggestion.x)}, ${esc(rc.suggestion.y)})</span></div>`
            : "";
        resultBlock = `
          <div class="struct-callout bad">
            <b>Failure reason: </b>${esc(rc.reason || "Reprojection error exceeded threshold")}
            ${sug}
          </div>
        `;
      }

      return `
        <div class="struct-card">
          <div class="struct-card-head">
            <span class="struct-tool-tag"><i class="dot" style="background:${dotColor}"></i>locate</span>
            <div style="display:flex;gap:5px;flex-wrap:wrap">
              ${validBadge}
              ${rc.outline_error ? `<span class="badge warn">⚠ outline_error</span>` : ""}
              ${reprojCls ? `<span class="badge ${reprojCls}">Reproj ${esc(reprojText)}</span>` : ""}
            </div>
          </div>
          ${errCallout}
          <div class="struct-grid">
            <div class="struct-kv">
              <div class="struct-kv-label">Marked Pixels (Camera &amp; Pixel)</div>
              <div class="struct-kv-val" style="display:flex;gap:5px;flex-wrap:wrap;margin-top:3px">${ptsHtml || "—"}</div>
            </div>
            ${
              !reprojCls && reprojText !== "—"
                ? `<div class="struct-kv"><div class="struct-kv-label">Reprojection Error (≤ 3.0 px limit)</div><div class="struct-kv-val">${esc(reprojText)}</div></div>`
                : ""
            }
          </div>
          ${resultBlock}
          ${isPrimary ? renderStructuredFooter(t, rc) : ""}
        </div>
      `;
    }

    if (name === "grasp" || name === "release") {
      const arms = Array.isArray(args.arms) ? args.arms : [];
      const rcArms = rc.arms || {};
      const armRows = (arms.length ? arms : Object.keys(rcArms))
        .map((arm) => {
          const ra = rcArms[arm] || {};
          const opMm = typeof ra.opening_m === "number" ? ra.opening_m * 1000.0 : null;
          const contact = ra.contact;
          const armCls = arm === "left" ? "info" : arm === "right" ? "orange" : "";
          const contactBadge =
            typeof contact === "boolean"
              ? `<span class="badge ${contact ? "ok" : "bad"}">${contact ? "✓ contact=true (grasped)" : "✗ contact=false (empty ≤4.0mm)"}</span>`
              : "";
          const slipBadge =
            ra.slip_suspected === true
              ? `<span class="badge bad">⚠ slip_suspected</span>`
              : "";
          const reqOpen =
            name === "release" && typeof args.opening_m === "number"
              ? `<span class="badge">Target ${(args.opening_m * 1000).toFixed(1)} mm</span>`
              : "";
          const gripDelta =
            typeof ra.opening_change_since_grasp_m === "number"
              ? `<span>· Δpost-grasp ${(ra.opening_change_since_grasp_m * 1000).toFixed(1)} mm</span>`
              : "";
          return `
            <div class="arm-move-box">
              <div class="arm-move-head">
                <span class="badge ${armCls}">${esc(arm.toUpperCase())} ARM</span>
                <div style="display:flex;gap:5px;flex-wrap:wrap">
                  ${contactBadge}
                  ${slipBadge}
                  ${reqOpen}
                </div>
              </div>
              <div class="pose-flow" style="margin-bottom:0">
                <span>Measured opening: <b>${opMm !== null ? opMm.toFixed(1) + " mm" : "—"}</b></span>
                <span class="muted-note">(contact threshold: 4.0 mm)</span>
                ${gripDelta}
                ${ra.pose ? `<span>· Pose ${esc(fmtXYZ(ra.pose))}</span>` : ""}
              </div>
            </div>
          `;
        })
        .join("");

      return `
        <div class="struct-card">
          <div class="struct-card-head">
            <span class="struct-tool-tag"><i class="dot" style="background:${dotColor}"></i>${esc(name)}</span>
            <div style="display:flex;gap:5px;flex-wrap:wrap">
              <span class="badge">arms: ${esc(arms.join(", ") || "—")}</span>
              ${stopReasonBadge(rc.stop_reason)}
            </div>
          </div>
          ${errCallout}
          ${armRows || `<div class="muted-note">No gripper receipt</div>`}
          ${isPrimary ? renderStructuredFooter(t, rc) : ""}
        </div>
      `;
    }

    if (name === "observe") {
      const cams = Array.isArray(args.cameras) ? args.cameras.join(", ") : "all (head, left_wrist, right_wrist)";
      const rcArms = rc.arms || {};
      const armSummary = ["left", "right"]
        .filter((a) => rcArms[a])
        .map((a) => {
          const ra = rcArms[a];
          const op = typeof ra.opening_m === "number" ? `${(ra.opening_m * 1000).toFixed(1)}mm` : "—";
          return `${a}: ${fmtXYZ(ra.pose)} (opening ${op})`;
        })
        .join("\n");
      return `
        <div class="struct-card">
          <div class="struct-card-head">
            <span class="struct-tool-tag"><i class="dot" style="background:${dotColor}"></i>observe</span>
            <span class="badge info">Observation refresh</span>
          </div>
          ${errCallout}
          <div class="struct-grid">
            <div class="struct-kv"><div class="struct-kv-label">Requested cameras</div><div class="struct-kv-val">${esc(cams)}</div></div>
            <div class="struct-kv"><div class="struct-kv-label">Returned cameras</div><div class="struct-kv-val">${esc((t.returned_cameras || []).join(", ") || "—")}</div></div>
          </div>
          ${armSummary ? `<pre class="code-box" style="max-height:90px">${esc(armSummary)}</pre>` : ""}
          ${isPrimary ? renderStructuredFooter(t, rc) : ""}
        </div>
      `;
    }

    if (name === "wait" || name === "finish") {
      const kvs =
        name === "wait"
          ? [
              ["Requested wait steps", args.steps !== undefined ? `${args.steps} steps` : "—"],
              ["Actual steps used", `${t.steps_used} steps`],
            ]
          : [
              ["Submitted status", args.status || rc.status || "completed"],
              ["Notes", args.reason || args.message || args.summary || "—"],
            ];
      return `
        <div class="struct-card">
          <div class="struct-card-head">
            <span class="struct-tool-tag"><i class="dot" style="background:${dotColor}"></i>${esc(name)}</span>
            ${stopReasonBadge(rc.stop_reason)}
          </div>
          ${errCallout}
          <div class="struct-grid">
            ${kvs
              .map(
                ([k, v]) =>
                  `<div class="struct-kv"><div class="struct-kv-label">${esc(k)}</div><div class="struct-kv-val">${esc(v)}</div></div>`
              )
              .join("")}
          </div>
          ${isPrimary ? renderStructuredFooter(t, rc) : ""}
        </div>
      `;
    }

    const isProgTarget = Boolean(
      t.program && (tc.id ? tc.id === t.program.call_id : isPrimary)
    );
    if ((name === "bash" || name === "run_python") && isProgTarget) {
      const prog = t.program;
      const sh = prog.shell || {};
      const rl = prog.relay || {};
      const subs = Array.isArray(prog.sub_actions) ? prog.sub_actions : [];
      const activeSub = getActiveSubAction(t, state.stepIndex, ep);

      const exitCls =
        sh.exit_class === "exit0"
          ? "ok"
          : sh.exit_class === "nonzero" || sh.exit_class === "no_exit_code"
          ? "bad"
          : "";
      const exitLabel =
        sh.exit_class === "no_exit_code"
          ? "no_exit_code"
          : sh.exit_code !== null && sh.exit_code !== undefined
          ? `exit ${sh.exit_code}`
          : sh.exit_class || "—";

      const pOut = rl.primary_outcome;
      const pOutCls =
        pOut === "completed"
          ? "ok"
          : pOut === "ended_episode"
          ? "info"
          : pOut
          ? "bad"
          : "";

      const refusedEntries = Object.entries(rl.refused || {});
      const runnerCallout = sh.runner_error
        ? `<div class="struct-callout bad"><b>Workspace sandbox error (runner_error): </b><span class="mono">${esc(sh.runner_error)}</span>${sh.container_restarted ? " · container restarted" : ""}</div>`
        : "";
      const toolErrCallout = prog.tool_error
        ? `<div class="struct-callout bad"><b>Tool error: </b><span class="mono">${esc(JSON.stringify(prog.tool_error))}</span></div>`
        : "";
      const refusedCallout = refusedEntries.length
        ? `<div class="struct-callout warn"><b>robot_relay refused sub-actions: </b>${refusedEntries
            .map(([k, v]) => `<span class="badge bad" style="margin-right:4px">${esc(k)} ×${v}</span>`)
            .join("")}</div>`
        : "";
      const inconsCallout =
        rl.consistent === false
          ? `<div class="struct-callout bad"><b>Relay count mismatch (INCONSISTENT): </b>recorded=${rl.program_actions_recorded} vs origin_receipts=${rl.origin_receipts_count}</div>`
          : "";

      // Sub-action proportional timeline + clickable list
      let subBlockHtml = "";
      if (subs.length) {
        const tapeSegs = subs
          .map((s) => {
            const prof = s.tool === "move" ? s.args?.profile || "approach" : "";
            const segCol =
              s.tool === "move" && prof === "precision"
                ? TOOL_COLORS.move_precision
                : TOOL_COLORS[s.tool] || "#64748b";
            const wFlex = Math.max(1, Number(s.steps_used) || 1);
            const isCur = activeSub && activeSub.sub_index === s.sub_index;
            return `<div class="subtape-seg ${isCur ? "active" : ""} ${s.warn ? "warn" : ""}" data-sub-step="${s.step_after}" style="flex:${wFlex} 0 8px;background:${segCol}" title="#${s.sub_index + 1} ${esc(s.summary)} (Step ${s.step_before}→${s.step_after}, ${s.steps_used} steps)"></div>`;
          })
          .join("");

        const rowsHtml = subs
          .map((s) => {
            const prof = s.tool === "move" ? s.args?.profile || "approach" : "";
            const dotCol =
              s.tool === "move" && prof === "precision"
                ? TOOL_COLORS.move_precision
                : TOOL_COLORS[s.tool] || "#64748b";
            const isCur = activeSub && activeSub.sub_index === s.sub_index;
            const sRes = s.result || {};
            const metaTags = [];
            if (sRes.stop_reason) {
              const srCls =
                sRes.stop_reason === "reached" || sRes.stop_reason === "completed"
                  ? "ok"
                  : sRes.stop_reason === "max_steps"
                  ? "warn"
                  : "bad";
              metaTags.push(`<span class="badge ${srCls}">${esc(sRes.stop_reason)}</span>`);
            }
            if (s.tool === "locate") {
              const lValid = s.locate_overlay ? s.locate_overlay.valid : Boolean(sRes.valid);
              metaTags.push(`<span class="badge ${lValid ? "ok" : "bad"}">${lValid ? "valid" : "invalid"}</span>`);
            }
            if (sRes.arms && typeof sRes.arms === "object") {
              for (const [aName, ar] of Object.entries(sRes.arms)) {
                if (!ar || typeof ar !== "object") continue;
                if (s.tool === "grasp" && typeof ar.contact === "boolean") {
                  metaTags.push(
                    `<span class="badge ${ar.contact ? "ok" : "bad"}">${esc(aName[0].toUpperCase())}:${ar.contact ? "contact" : "empty"}</span>`
                  );
                } else if (s.tool === "move" && typeof ar.position_error_m === "number") {
                  metaTags.push(
                    `<span class="badge">${esc(aName[0].toUpperCase())}:${(ar.position_error_m * 1000).toFixed(1)}mm</span>`
                  );
                }
                if (ar.slip_suspected === true) {
                  metaTags.push(`<span class="badge bad">⚠slip</span>`);
                }
              }
            }
            if (sRes.error) {
              metaTags.push(`<span class="badge bad">error</span>`);
            }
            const playBtn =
              s.step_after > s.step_before
                ? `<button type="button" class="sub-play-btn" data-sub-start="${s.step_before}" data-sub-end="${s.step_after}" title="Loop this sub-action (Step ${s.step_before}→${s.step_after})">▶</button>`
                : "";
            return `
              <div class="subaction-row ${isCur ? "active" : ""} ${s.warn ? "warn" : ""}" data-sub-step="${s.step_after}">
                <div class="subaction-main">
                  <span class="subaction-idx">#${s.sub_index + 1}</span>
                  <i class="dot" style="background:${dotCol};flex-shrink:0"></i>
                  <span class="subaction-sum">${esc(s.summary)}</span>
                </div>
                <div class="subaction-meta">
                  ${metaTags.join("")}
                  <span class="mono muted-note">${s.step_before}→${s.step_after} (${s.steps_used} steps)</span>
                  ${playBtn}
                </div>
              </div>
            `;
          })
          .join("");

        subBlockHtml = `
          <div class="subaction-section">
            <div class="subaction-head">
              <span>Relayed sub-action stream (${subs.length} calls · click to jump step)</span>
              ${typeof rl.elapsed_s === "number" ? `<span class="mono muted-note">relay ${rl.elapsed_s.toFixed(2)}s</span>` : ""}
            </div>
            <div class="subaction-tape">${tapeSegs}</div>
            <div class="subaction-list">${rowsHtml}</div>
          </div>
        `;
      }

      const codeTitle = prog.is_heredoc
        ? "Inline Python program (extracted from bash heredoc)"
        : prog.shipped_script
        ? `Skill script (${prog.shipped_script})`
        : name === "run_python"
        ? "Python program code"
        : "Shell command";
      const codeText = prog.code || prog.raw_command || "";
      const outCombined = [prog.stdout, prog.stderr ? `[stderr]\n${prog.stderr}` : ""]
        .filter(Boolean)
        .join("\n")
        .trim();

      return `
        <div class="struct-card prog-card">
          <div class="struct-card-head">
            <span class="struct-tool-tag"><i class="dot" style="background:${dotColor}"></i>${esc(name)}</span>
            <div style="display:flex;gap:5px;flex-wrap:wrap">
              ${prog.is_heredoc ? `<span class="badge indigo">python heredoc</span>` : ""}
              ${prog.shipped_script ? `<span class="badge warn" title="${esc(prog.shipped_script)}">Skill script</span>` : ""}
              <span class="badge ${exitCls}">${esc(exitLabel)}</span>
              ${sh.timed_out ? `<span class="badge bad">TIMEOUT</span>` : ""}
              ${sh.traceback ? `<span class="badge bad">Traceback</span>` : ""}
              <span class="badge ${subs.length ? "info" : ""}">${subs.length} relayed</span>
              ${pOut ? `<span class="badge ${pOutCls}">S-2: ${esc(pOut)}</span>` : ""}
              ${typeof sh.duration_s === "number" ? `<span class="badge">${sh.duration_s.toFixed(2)}s</span>` : ""}
            </div>
          </div>
          ${errCallout}
          ${runnerCallout}
          ${toolErrCallout}
          ${refusedCallout}
          ${inconsCallout}
          ${subBlockHtml}
          <div class="struct-kv" style="margin-bottom:6px">
            <div class="struct-kv-label" style="display:flex;justify-content:space-between;align-items:center">
              <span>${esc(codeTitle)}</span>
              <button type="button" class="copy-code-btn copy-json-btn">Copy code</button>
            </div>
            <pre class="code-box prog-code-box" style="max-height:220px;margin-top:4px">${esc(codeText || "—")}</pre>
          </div>
          ${
            prog.is_heredoc && prog.raw_command && prog.raw_command !== prog.code
              ? renderRawDetails("Full raw bash command (with heredoc wrapper)", prog.raw_command)
              : ""
          }
          ${
            outCombined
              ? `<div class="struct-kv" style="margin-top:6px"><div class="struct-kv-label">Program output (stdout &amp; stderr)</div><pre class="code-box" style="max-height:150px;margin-top:4px">${esc(outCombined.slice(0, 1600))}</pre></div>`
              : ""
          }
          ${isPrimary || isProgTarget ? renderStructuredFooter(t, rc) : ""}
        </div>
      `;
    }

    if (name === "bash" || name === "run_python" || name === "read" || name === "edit" || name === "write") {
      const cmdOrPath =
        name === "bash"
          ? args.command || ""
          : args.path || args.file_path || args.file || "";
      const exitCode = rc.exit_code ?? rc.returncode ?? rc.status_code;
      const outPreview =
        rc.stdout || rc.output || rc.content || rc._text || (typeof t.observation_raw === "string" ? t.observation_raw : "");
      return `
        <div class="struct-card">
          <div class="struct-card-head">
            <span class="struct-tool-tag"><i class="dot" style="background:${dotColor}"></i>${esc(name)}</span>
            <div style="display:flex;gap:5px">
              ${
                exitCode !== undefined
                  ? `<span class="badge ${Number(exitCode) === 0 ? "ok" : "bad"}">exit: ${esc(exitCode)}</span>`
                  : ""
              }
            </div>
          </div>
          ${errCallout}
          <div class="struct-kv" style="margin-bottom:6px">
            <div class="struct-kv-label">${name === "bash" ? "Command" : "Target file (path)"}</div>
            <div class="struct-kv-val">${esc(String(cmdOrPath).slice(0, 320) || "—")}</div>
          </div>
          ${
            outPreview
              ? `<div class="struct-kv"><div class="struct-kv-label">Output preview</div><pre class="code-box" style="max-height:140px;margin-top:4px">${esc(String(outPreview).slice(0, 800))}</pre></div>`
              : ""
          }
          ${isPrimary ? renderStructuredFooter(t, rc) : ""}
        </div>
      `;
    }

    // Generic structured card fallback
    const argEntries = Object.entries(args).slice(0, 6);
    return `
      <div class="struct-card">
        <div class="struct-card-head">
          <span class="struct-tool-tag"><i class="dot" style="background:${dotColor}"></i>${esc(name)}</span>
          ${stopReasonBadge(rc.stop_reason)}
        </div>
        ${errCallout}
        ${
          argEntries.length
            ? `<div class="struct-grid">${argEntries
                .map(
                  ([k, v]) =>
                    `<div class="struct-kv"><div class="struct-kv-label">${esc(k)}</div><div class="struct-kv-val">${esc(typeof v === "string" ? v.slice(0, 120) : JSON.stringify(v).slice(0, 120))}</div></div>`
                )
                .join("")}</div>`
            : `<div class="muted-note">No arguments</div>`
        }
        ${isPrimary ? renderStructuredFooter(t, rc) : ""}
      </div>
    `;
  }

  // ---------- Right Inspector Tabs ----------
  function renderTurnInspector() {
    const ep = state.episode;
    const box = $("tab-turn");
    if (!ep || !ep.turns.length) {
      box.innerHTML = `<div class="empty-hint">No turn data</div>`;
      return;
    }
    const t = ep.turns[state.turnIndex];
    const rc = t.receipt || {};
    const warn = isTurnWarn(t);

    // 1. Planner Context & Token Pill Row
    const totIn = (t.usage.input || 0) + (t.usage.cacheRead || 0);
    const cachePct = totIn > 0 ? ((t.usage.cacheRead / totIn) * 100).toFixed(1) : "0.0";
    const staleList = CAMERAS.filter((c) => t.planner_input_views[c]?.is_stale);

    const ctxBlock = `
      <div class="io-block">
        <div class="io-head">
          <span>1. Planner Input Context (Turn ${t.index})</span>
          <span class="mono">Step ${t.step_before}</span>
        </div>
        <div class="kv-pills" style="margin-bottom:0">
          <span class="kv-pill">Messages: ${t.context_stats.message_count}</span>
          <span class="kv-pill">Context images: ${t.context_stats.images_in_context}</span>
          <span class="kv-pill">Prompt: ${totIn.toLocaleString()} tok (cache ${cachePct}%)</span>
          <span class="kv-pill">Output: ${t.usage.output} tok</span>
          ${
            staleList.length
              ? `<span class="kv-pill warn" title="Switch to 'Planner Input Views' above to inspect stale frames">Stale wrist views: ${staleList.join(", ")}</span>`
              : `<span class="kv-pill ok">All 3 cameras fresh</span>`
          }
        </div>
      </div>
    `;

    // 2. Structured Tool Call & Receipt Cards + Collapsible Raw JSON
    const reasonHtml = t.reasoning_content
      ? `<details class="raw-json-details" style="margin-bottom:8px"><summary><span>▸ Show reasoning</span></summary><pre class="code-box">${esc(t.reasoning_content)}</pre></details>`
      : "";
    const textHtml = t.assistant_text
      ? `<div class="prose-box" style="margin-bottom:8px">${esc(t.assistant_text)}</div>`
      : "";

    const cardsHtml = t.tool_calls.length
      ? t.tool_calls.map((tc, i) => renderStructuredCard(tc, t, ep, i === 0)).join("")
      : `<div class="struct-callout bad"><b>No tool call (text_only): </b>Plain-text output ends the episode immediately in single-turn Pi mode.</div>`;

    const rawArgsText = t.tool_calls.length
      ? JSON.stringify(
          t.tool_calls.length === 1 ? t.tool_calls[0].args : t.tool_calls.map((c) => ({ name: c.name, args: c.args })),
          null,
          2
        )
      : "{}";
    const rawRcText = Object.keys(rc).length
      ? JSON.stringify(rc, null, 2)
      : t.observation_raw || "(No environment step executed this turn)";

    const actionBlock = `
      <div class="io-block ${warn ? "warn" : "good"}">
        <div class="io-head">
          <span>2. Tool Call &amp; Execution Receipt (Structured)</span>
          <span class="mono">Step ${t.step_before}→${t.step_after}${t.finish_reason ? ` · ${esc(t.finish_reason)}` : ""}</span>
        </div>
        ${reasonHtml}
        ${textHtml}
        ${cardsHtml}
        ${t.tool_calls.length ? renderRawDetails("Raw Arguments JSON", rawArgsText) : ""}
        ${renderRawDetails("Raw Receipt JSON", rawRcText)}
      </div>
    `;

    // Final text & Official Evaluation summary if on last turn
    let finalBlock = "";
    if (t.index === ep.turns.length - 1 && (ep.meta.final_text || ep.meta.score_tiers.length)) {
      const tiersHtml = (ep.meta.score_tiers || [])
        .map(
          (st) =>
            `<span class="kv-pill ${st.achieved ? "ok" : "bad"}">Tier ${st.score}: ${st.achieved ? "✓ Met" : "✗ Missed"} (${esc(st.label || st.name || "")})</span>`
        )
        .join("");
      finalBlock = `
        <div class="io-block">
          <div class="io-head"><span>Episode Summary &amp; Official Score Tiers</span><span>Score ${fmtNum(ep.meta.native_score, 2)}</span></div>
          ${tiersHtml ? `<div class="kv-pills">${tiersHtml}</div>` : ""}
          ${ep.meta.final_text ? `<div class="prose-box">${esc(ep.meta.final_text)}</div>` : ""}
        </div>
      `;
    }

    box.innerHTML = ctxBlock + actionBlock + finalBlock;

    box.querySelectorAll(".copy-json-btn").forEach((btn) => {
      btn.addEventListener("click", (ev) => {
        ev.preventDefault();
        ev.stopPropagation();
        const pre =
          btn.closest("details")?.querySelector("pre.code-box") ||
          btn.closest(".struct-kv")?.querySelector("pre.code-box");
        copyText(pre ? pre.textContent : "", btn);
      });
    });

    box.querySelectorAll("[data-sub-step]").forEach((el) => {
      el.addEventListener("click", (ev) => {
        if (ev.target.closest(".sub-play-btn")) return;
        stopPlayback();
        state.camMode = "live";
        syncCamModeButtons();
        selectStep(Number(el.dataset.subStep));
      });
    });

    box.querySelectorAll(".sub-play-btn").forEach((btn) => {
      btn.addEventListener("click", (ev) => {
        ev.preventDefault();
        ev.stopPropagation();
        const sStart = Number(btn.dataset.subStart);
        const sEnd = Number(btn.dataset.subEnd);
        startSubActionPlayback(sStart, sEnd);
      });
    });
  }

  function renderStreamList() {
    const ep = state.episode;
    if (!ep) return;
    const q = $("stream-search").value.trim().toLowerCase();
    const tf = $("stream-tool-filter").value;

    const rows = ep.turns.filter((t) => {
      if (tf === "issues" && !isTurnWarn(t)) return false;
      if (tf === "programs") {
        const hasRelayed =
          t.program &&
          ((t.program.sub_actions && t.program.sub_actions.length > 0) ||
            (t.program.relay && (t.program.relay.program_actions_recorded || 0) > 0) ||
            (t.program.relay && Object.keys(t.program.relay.refused || {}).length > 0));
        if (!hasRelayed) return false;
      } else if (tf !== "all" && tf !== "issues" && t.primary_tool !== tf) {
        return false;
      }
      if (!q) return true;
      const subHay = t.program?.sub_actions ? JSON.stringify(t.program.sub_actions) : "";
      const hay = `${t.index} ${t.primary_tool} ${JSON.stringify(t.tool_calls)} ${subHay} ${t.observation_raw} ${t.assistant_text}`.toLowerCase();
      return hay.includes(q);
    });

    $("stream-list").innerHTML = rows
      .map((t) => {
        const sum = t.tool_calls[0] ? t.tool_calls[0].summary : "text_only (no tool call)";
        const rc = t.receipt || {};
        const subN = t.program?.sub_actions?.length || 0;
        const pOut = t.program?.relay?.primary_outcome || t.program?.shell?.exit_class || "";
        const tag =
          (t.program && (subN > 0 || pOut)
            ? `${subN ? `${subN} relayed` : ""}${subN && pOut ? "·" : ""}${pOut}`
            : "") ||
          rc.stop_reason ||
          (rc.valid !== undefined ? `valid=${rc.valid}` : "") ||
          (rc.error ? "error" : "");
        const warnCls = isTurnWarn(t) ? "style='border-left:3px solid var(--red)'" : "";
        const active = t.index === state.turnIndex ? "active" : "";
        const subToolsHint =
          subN > 0
            ? ` · [${t.program.sub_actions.map((s) => s.tool).join("→")}]`
            : "";
        return `
          <div class="stream-row ${active}" data-turn="${t.index}" ${warnCls}>
            <div class="stream-row-top">
              <span><b>#${t.index}</b> ${esc(sum)}</span>
              <span>${esc(tag)} · ${t.steps_used} steps</span>
            </div>
            <div class="stream-row-sub">
              Step ${t.step_before}→${t.step_after} · ${rc.steps_remaining ?? "—"} left${esc(subToolsHint)}
              ${t.assistant_text ? " · 💬 " + esc(t.assistant_text.slice(0, 60)) : ""}
            </div>
          </div>
        `;
      })
      .join("");

    $("stream-list").querySelectorAll(".stream-row").forEach((el) => {
      el.addEventListener("click", () => selectTurn(Number(el.dataset.turn), "end"));
    });
  }

  function summarizeTurnGroupHeader(turnObj, msgs) {
    const imgCount = msgs.reduce((acc, m) => acc + ((m.images && m.images.length) || 0), 0);
    const imgNote = imgCount > 0 ? ` · +${imgCount} img` : "";
    if (!turnObj) {
      const roles = msgs.map((m) => m.role).join("+");
      return `Message group (${roles})${imgNote}`;
    }
    const tc = turnObj.tool_calls && turnObj.tool_calls[0];
    const rc = turnObj.receipt || {};
    let desc = "text_only";
    if (tc) {
      const a = tc.args || {};
      if (tc.name === "move") {
        const arms = (a.targets || [])
          .map((x) => (x.arm === "left" ? "L" : x.arm === "right" ? "R" : x.arm))
          .filter(Boolean)
          .join("+");
        const prof = a.profile || "approach";
        desc = `move(${arms || "?"}, ${prof})`;
      } else if (tc.name === "locate") {
        const cams = (a.points || []).map((p) => p.camera).filter(Boolean).join("+");
        desc = `locate(${cams || "?"})`;
      } else if (tc.name === "grasp" || tc.name === "release") {
        const arms = (a.arms || [])
          .map((x) => (x === "left" ? "L" : x === "right" ? "R" : x))
          .join("+");
        desc = `${tc.name}(${arms || "?"})`;
      } else {
        desc = tc.summary || tc.name;
      }
    }
    let outcome = "";
    if (turnObj.program) {
      const subN = turnObj.program.sub_actions?.length || 0;
      const pOut = turnObj.program.relay?.primary_outcome || turnObj.program.shell?.exit_class || "";
      if (subN > 0 || pOut) {
        outcome = ` → ${subN ? `${subN} relayed` : ""}${subN && pOut ? "·" : ""}${pOut}`;
      }
    } else if (rc.error) outcome = " → error";
    else if (rc.stop_reason) outcome = ` → ${rc.stop_reason}`;
    else if (typeof rc.valid === "boolean") outcome = rc.valid ? " → valid" : " → invalid";
    else if (turnObj.primary_tool === "grasp" && rc.arms) {
      const anyFalse = Object.values(rc.arms).some((x) => x && x.contact === false);
      outcome = anyFalse ? " → no_contact" : " → contact";
    }
    return `Turn ${turnObj.index} · ${desc}${outcome}${imgNote}`;
  }

  function groupContextMessages(ctxData, ep) {
    const msgs = ctxData.messages || [];
    const groups = [];
    const sysMsgs = [];
    let i = 0;
    while (i < msgs.length && (msgs[i].role === "system" || (i === 1 && msgs[i].role === "user"))) {
      sysMsgs.push(msgs[i]);
      i += 1;
    }
    if (sysMsgs.length) {
      const initImgs = sysMsgs.reduce((acc, m) => acc + ((m.images && m.images.length) || 0), 0);
      groups.push({
        id: "sys",
        kind: "system",
        turnIndex: -1,
        title: `System & Task · ${sysMsgs.length} msgs${initImgs ? ` · ${initImgs} init imgs` : ""}`,
        color: "#fbbf24",
        warn: false,
        imgCount: initImgs,
        messages: sysMsgs,
      });
    }

    let turnSeq = 0;
    while (i < msgs.length) {
      const chunk = [msgs[i]];
      i += 1;
      while (i < msgs.length && msgs[i].role !== "assistant") {
        chunk.push(msgs[i]);
        i += 1;
      }
      const turnObj = ep.turns[turnSeq] || null;
      const imgCount = chunk.reduce((acc, m) => acc + ((m.images && m.images.length) || 0), 0);
      groups.push({
        id: `turn-${turnSeq}`,
        kind: "turn",
        turnIndex: turnSeq,
        title: summarizeTurnGroupHeader(turnObj, chunk),
        color: turnObj ? getTurnColor(turnObj) : "#64748b",
        warn: turnObj ? isTurnWarn(turnObj) : false,
        imgCount,
        messages: chunk,
      });
      turnSeq += 1;
    }
    return groups;
  }

  function renderSingleMsgCard(m, epId) {
    const blocksHtml = (m.blocks || [])
      .map((b) =>
        b.type === "image_placeholder"
          ? `<span class="kv-pill ok">${esc(b.summary)}</span>`
          : `<pre class="code-box" style="margin-top:4px">${esc(b.text)}</pre>`
      )
      .join("");
    const imgsHtml =
      m.images && m.images.length
        ? `<div class="msg-img-strip">` +
          m.images
            .map(
              (im) => `
                <figure class="msg-thumb">
                  <img loading="lazy" src="/api/artifact?id=${encodeURIComponent(epId)}&hash=${encodeURIComponent(im.hash)}&fmt=jpeg" alt="${esc(im.label)}" />
                  <figcaption>${esc(im.label)}</figcaption>
                </figure>
              `
            )
            .join("") +
          `</div>`
        : "";
    const tcHtml = m.tool_calls
      ? `<pre class="code-box" style="margin-top:4px">${esc(JSON.stringify(m.tool_calls, null, 2))}</pre>`
      : "";
    return `
      <div class="msg-card">
        <div class="msg-role ${esc(m.role)}">[${m.index}] ${esc(m.role)} ${m.name ? `(${esc(m.name)})` : ""}</div>
        ${blocksHtml}
        ${tcHtml}
        ${imgsHtml}
      </div>
    `;
  }

  function renderMessageGroups(ctxData, ep) {
    const container = $("msg-groups-container");
    if (!container) return;
    const allGroups = groupContextMessages(ctxData, ep);
    const turnGroups = allGroups.filter((g) => g.kind === "turn");
    const totalTurns = turnGroups.length;
    const latestTurnIdx = totalTurns > 0 ? turnGroups[totalTurns - 1].turnIndex : -1;
    const q = state.msgSearch.trim().toLowerCase();

    const filtered = allGroups.filter((g) => {
      if (state.msgFilter === "recent5") {
        if (g.kind === "system") return false;
        if (g.turnIndex < totalTurns - 5) return false;
      } else if (state.msgFilter === "images") {
        if (g.imgCount <= 0) return false;
      } else if (state.msgFilter === "warn") {
        if (!g.warn) return false;
      }
      if (q) {
        const hay = `${g.title} ${JSON.stringify(g.messages)}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });

    if (!filtered.length) {
      container.innerHTML = `<div class="empty-hint">No messages match the current filter / search</div>`;
      return;
    }

    container.innerHTML = filtered
      .map((g) => {
        const isLatest = g.kind === "turn" && g.turnIndex === latestTurnIdx;
        let isOpen = false;
        if (state.msgForceExpand !== null) {
          isOpen = state.msgForceExpand;
        } else if (q) {
          isOpen = true;
        } else if (g.kind === "system") {
          isOpen = totalTurns === 0;
        } else {
          isOpen = g.turnIndex >= totalTurns - 3;
        }
        const badges = [];
        if (isLatest) badges.push(`<span class="badge info">New this turn</span>`);
        if (g.warn) badges.push(`<span class="badge bad">Anomaly</span>`);
        if (g.imgCount > 0) badges.push(`<span class="badge ok">${g.imgCount} img</span>`);
        const innerHtml = g.messages.map((m) => renderSingleMsgCard(m, ep.id)).join("");
        return `
          <details class="msg-group ${isLatest ? "latest-group" : ""} ${g.warn ? "warn-group" : ""}" ${isOpen ? "open" : ""}>
            <summary>
              <span class="msg-group-title">
                <i class="dot" style="background:${g.color};flex-shrink:0"></i>
                <span>${esc(g.title)}</span>
              </span>
              <span class="msg-group-meta">${badges.join("")}</span>
            </summary>
            <div class="msg-group-body">${innerHtml}</div>
          </details>
        `;
      })
      .join("");
  }

  function syncMdToggleButton() {
    const btn = $("btn-md-toggle");
    if (!btn) return;
    const show = state.ctxSubtab === "task" || state.ctxSubtab === "sys";
    btn.hidden = !show;
    btn.textContent = state.ctxMarkdownMode ? "Markdown ✓" : "Raw text";
    btn.classList.toggle("active", state.ctxMarkdownMode);
  }

  async function renderContextTab() {
    const ep = state.episode;
    const body = $("ctx-body");
    if (!ep) return;
    const p = ep.prompts || {};
    syncMdToggleButton();

    if (state.ctxSubtab === "task") {
      const txt = p.context_md || p.task_prompt || "No task description";
      body.innerHTML = state.ctxMarkdownMode
        ? renderMarkdown(txt)
        : `<pre class="code-box" style="max-height:none">${esc(txt)}</pre>`;
    } else if (state.ctxSubtab === "sys") {
      const txt = p.system_prompt || "No system prompt";
      body.innerHTML = state.ctxMarkdownMode
        ? renderMarkdown(txt)
        : `<pre class="code-box" style="max-height:none">${esc(txt)}</pre>`;
    } else if (state.ctxSubtab === "recipe") {
      body.innerHTML = `
        <div class="io-block" style="margin-bottom:8px">
          <div class="io-head"><span>source.txt (code version)</span></div>
          <pre class="code-box">${esc(p.source_txt || "Not recorded")}</pre>
        </div>
        <div class="io-block">
          <div class="io-head"><span>recipe.yaml (active run recipe)</span></div>
          <pre class="code-box" style="max-height:none">${esc(p.recipe_yaml || "Not recorded")}</pre>
        </div>
      `;
    } else if (state.ctxSubtab === "messages") {
      const key = `${ep.id}:${state.turnIndex}`;
      body.innerHTML = `<div class="empty-hint">Loading full request message stack for Turn ${state.turnIndex}…</div>`;
      let ctxData = state.turnContextCache.get(key);
      if (!ctxData) {
        const resp = await fetch(`/api/turn_context?id=${encodeURIComponent(ep.id)}&turn=${state.turnIndex}`);
        ctxData = await resp.json();
        state.turnContextCache.set(key, ctxData);
      }
      if (ctxData.error) {
        body.innerHTML = `<div class="empty-hint">${esc(ctxData.error)}</div>`;
        return;
      }
      state.msgForceExpand = null;
      const filterChips = [
        ["all", "All"],
        ["recent5", "Last 5 turns"],
        ["images", "With images"],
        ["warn", "Anomalies"],
      ];
      body.innerHTML = `
        <div class="msg-controls">
          <div class="msg-controls-row">
            <div class="kv-pills" style="margin-bottom:0">
              <span class="kv-pill">Turn ${ctxData.turn_index} request context</span>
              <span class="kv-pill">Messages: ${ctxData.message_count}</span>
              <span class="kv-pill ok">Total images: ${ctxData.image_block_count}</span>
            </div>
            <div style="display:flex;gap:5px">
              <button type="button" id="btn-msg-expand-all" class="mini-action-btn">Expand all</button>
              <button type="button" id="btn-msg-collapse-all" class="mini-action-btn">Collapse all</button>
            </div>
          </div>
          <div class="msg-controls-row">
            <div class="filter-chips" id="msg-filter-chips">
              ${filterChips
                .map(
                  ([k, label]) =>
                    `<button type="button" class="chip ${state.msgFilter === k ? "active" : ""}" data-mfilter="${k}">${label}</button>`
                )
                .join("")}
            </div>
            <input type="search" id="msg-search-input" class="msg-search-input" value="${esc(state.msgSearch)}" placeholder="Search tool / coords / keyword…" />
          </div>
        </div>
        <div id="msg-groups-container"></div>
      `;

      renderMessageGroups(ctxData, ep);

      $("btn-msg-expand-all").addEventListener("click", () => {
        state.msgForceExpand = true;
        renderMessageGroups(ctxData, ep);
      });
      $("btn-msg-collapse-all").addEventListener("click", () => {
        state.msgForceExpand = false;
        renderMessageGroups(ctxData, ep);
      });
      body.querySelectorAll("#msg-filter-chips .chip").forEach((btn) => {
        btn.addEventListener("click", () => {
          body.querySelectorAll("#msg-filter-chips .chip").forEach((x) => x.classList.remove("active"));
          btn.classList.add("active");
          state.msgFilter = btn.dataset.mfilter;
          renderMessageGroups(ctxData, ep);
        });
      });
      $("msg-search-input").addEventListener("input", (ev) => {
        state.msgSearch = ev.target.value;
        renderMessageGroups(ctxData, ep);
      });
    }
  }

  function renderDiagnosticsTab() {
    const ep = state.episode;
    const box = $("tab-diag");
    if (!ep) return;
    const d = ep.diagnostics;
    const app = d.move_profiles.approach || { calls: 0, steps: 0 };
    const prec = d.move_profiles.precision || { calls: 0, steps: 0 };

    // 1. Full tool inventory (including 0-count tools)
    const inv = d.tool_inventory || {
      total_calls: Object.entries(d.tool_counts || {})
        .filter(([k]) => k !== "text_only")
        .reduce((a, [, v]) => a + v, 0),
      text_only_turns: (d.tool_counts && d.tool_counts.text_only) || 0,
      groups: [
        {
          id: "all",
          label: "All Tools",
          items: Object.entries(d.tool_counts || {}).map(([name, count]) => ({ name, count })),
        },
      ],
    };

    const toolGroupsHtml = (inv.groups || [])
      .map((grp) => {
        const cells = (grp.items || [])
          .map((it) => {
            const c = Number(it.count || 0);
            const rcCnt = Number(it.relayed_count || 0);
            const anyUsed = c > 0 || rcCnt > 0;
            const dotColor = TOOL_COLORS[it.name] || "#64748b";
            const extraNote =
              it.name === "move"
                ? ` title="Direct: ${c} + Relayed: ${rcCnt} · approach: ${app.calls} (${app.steps} steps) / precision: ${prec.calls} (${prec.steps} steps)"`
                : anyUsed
                ? ` title="Direct: ${c} · Relayed: ${rcCnt} (click to filter in All Turns)"`
                : ` title="${esc(it.name)} was not called in this episode"`;
            const relayBadge =
              rcCnt > 0 ? `<small class="relayed-pill">+${rcCnt} relayed</small>` : "";
            return `
              <div class="tool-inv-cell ${anyUsed ? "nonzero" : "zero"}" data-filter-tool="${anyUsed ? esc(it.name) : ""}" data-direct-count="${c}" data-relayed-count="${rcCnt}"${extraNote}>
                <span class="tool-inv-name"><i class="dot" style="background:${dotColor};flex-shrink:0"></i>${esc(it.name)}</span>
                <span class="tool-inv-count">${c}${relayBadge}</span>
              </div>
            `;
          })
          .join("");
        return `
          <div class="tool-inv-group">
            <div class="tool-inv-group-title">${esc(grp.label)}</div>
            <div class="tool-inv-grid">${cells}</div>
          </div>
        `;
      })
      .join("");

    // 1b. Program control & relay metrics (S-0..S-3, M-5t, P_consistency)
    const pm = d.program_metrics;
    let progDiagHtml = "";
    if (pm) {
      const cons = pm.consistency || "unchecked";
      const consBadgeCls = cons === "ok" ? "ok" : cons === "INCONSISTENT" ? "bad" : "";
      const consLabel =
        cons === "ok"
          ? `P_consistency ok (${pm.origin_receipts} relayed)`
          : cons === "INCONSISTENT"
          ? `INCONSISTENT (recorded=${pm.program_actions_recorded} vs receipts=${pm.origin_receipts})`
          : "Unchecked / no program receipts";
      const fmtShare = (sh) =>
        sh && typeof sh.call_share === "number"
          ? `${(sh.call_share * 100).toFixed(1)}%`
          : "—";
      const s0 = pm.s0 || { attempts: 0, acted_calls: 0, exit_counts: {} };
      const s1a = pm.s1a || { n: 0, program_n: 0, steps: 0, program_steps: 0 };
      const s1b = pm.s1b || { n: 0, program_n: 0, steps: 0, program_steps: 0 };
      const s2 = pm.s2 || { counts: {}, refusal_codes: {}, calls: [] };
      const s3 = pm.s3 || {};
      const m5t = pm.m5t || {};

      const s2CountPills = Object.entries(s2.counts || {})
        .map(([k, v]) => {
          const cls =
            k === "completed"
              ? "ok"
              : k === "ended_episode"
              ? ""
              : "bad";
          return `<span class="kv-pill ${cls}">${esc(k)}: ${v}</span>`;
        })
        .join("");
      const s2RefusalPills = Object.entries(s2.refusal_codes || {})
        .map(([k, v]) => `<span class="kv-pill bad">refused:${esc(k)} ×${v}</span>`)
        .join("");
      const s2TurnPills = (s2.calls || [])
        .filter((c) => typeof c.turn === "number")
        .map((c) => {
          const cls =
            c.primary === "completed"
              ? "ok"
              : c.primary === "ended_episode"
              ? ""
              : "bad";
          return `<span class="kv-pill ${cls}" style="cursor:pointer" data-turn="${c.turn}" title="Jump to Turn ${c.turn}">T${c.turn}: ${c.actions} act · ${esc(c.primary)}</span>`;
        })
        .join("");
      const m5TransPills = (m5t.transports || [])
        .map(
          (tr, idxT) =>
            `<span class="kv-pill ${tr.used_program ? "ok" : ""}" style="cursor:pointer" data-turn="${tr.turn_end}" title="Rigid body ${esc(tr.body)} (Step ${tr.step_start}→${tr.step_end})">Transport #${idxT + 1}(${esc(tr.arm[0].toUpperCase())}): T${tr.turn_start}→T${tr.turn_end} (${tr.turns}t/${tr.calls} act${tr.used_program ? "·prog" : ""})</span>`
        )
        .join("");

      progDiagHtml = `
        <div class="io-block ${cons === "INCONSISTENT" ? "warn" : ""}">
          <div class="io-head">
            <span>Program Control &amp; Relay Metrics (S-0..S-3, M-5t)</span>
            <span class="badge ${consBadgeCls}">${esc(consLabel)}</span>
          </div>
          <div class="diag-grid" style="margin-bottom:8px">
            <div class="diag-stat">
              <b>${fmtShare(s1a)} <small class="muted-note">(${s1a.program_n}/${s1a.n})</small></b>
              <span>S-1a physical program share · step share ${s1a.step_share !== null && s1a.step_share !== undefined ? `${(s1a.step_share * 100).toFixed(1)}%` : "—"}</span>
            </div>
            <div class="diag-stat">
              <b>${fmtShare(s1b)} <small class="muted-note">(${s1b.program_n}/${s1b.n})</small></b>
              <span>S-1b total program share incl. sensing (move/grasp/release/wait/observe/locate)</span>
            </div>
            <div class="diag-stat">
              <b>${s3.mean_actions !== null && s3.mean_actions !== undefined ? s3.mean_actions.toFixed(2) : "—"} <small class="muted-note">(median ${s3.median_actions ?? "—"})</small></b>
              <span>S-3 mean actions per acting program (physical ${s3.mean_physical_actions ?? "—"} · max ${s3.max_actions ?? "—"})</span>
            </div>
            <div class="diag-stat">
              <b>${
                m5t.has_rigid_truth
                  ? `${m5t.mean_turns !== null && m5t.mean_turns !== undefined ? m5t.mean_turns.toFixed(2) + " turns" : "0 transports"}`
                  : "—"
              }</b>
              <span>${
                m5t.has_rigid_truth
                  ? `M-5t model turns per transport (${m5t.transports_n} transports · mean calls ${m5t.mean_calls ?? "—"})`
                  : "M-5t rigid-body transport turns (no rigid ground truth or T8 fold_clothes)"
              }</span>
            </div>
          </div>
          <div class="struct-kv" style="margin-bottom:6px">
            <div class="struct-kv-label">S-0 Program Execution Funnel (bash / run_python)</div>
            <div class="kv-pills" style="margin-top:4px;margin-bottom:0">
              <span class="kv-pill">Attempts: ${s0.attempts}</span>
              <span class="kv-pill ${s0.acted_calls > 0 ? "ok" : ""}">Robot-acting: ${s0.acted_calls}</span>
              <span class="kv-pill ok">exit0: ${s0.exit_counts?.exit0 || 0}</span>
              ${s0.exit_counts?.nonzero ? `<span class="kv-pill bad">nonzero: ${s0.exit_counts.nonzero}</span>` : ""}
              ${s0.exit_counts?.no_exit_code ? `<span class="kv-pill bad">no_exit_code: ${s0.exit_counts.no_exit_code}</span>` : ""}
              ${s0.traceback_calls ? `<span class="kv-pill bad">Traceback: ${s0.traceback_calls}</span>` : ""}
              ${s0.runner_error_calls ? `<span class="kv-pill bad">runner_error: ${s0.runner_error_calls}</span>` : ""}
              ${s0.timed_out_calls ? `<span class="kv-pill warn">Timed out: ${s0.timed_out_calls}</span>` : ""}
              <span class="kv-pill">Skill scripts: ${s0.shipped_script_calls || 0}</span>
              <span class="kv-pill">Read SKILL.md: ${s0.read_skill_md ? "Yes" : "No"}</span>
            </div>
          </div>
          ${
            s2CountPills || s2RefusalPills || s2TurnPills
              ? `<div class="struct-kv" style="margin-bottom:6px">
                  <div class="struct-kv-label">S-2 Program Outcome Breakdown (${s2.total_acting_or_refused || 0} relay calls)</div>
                  <div class="kv-pills" style="margin-top:4px;margin-bottom:4px">${s2CountPills}${s2RefusalPills}</div>
                  ${s2TurnPills ? `<div class="kv-pills" style="margin-bottom:0">${s2TurnPills}</div>` : ""}
                </div>`
              : ""
          }
          ${
            m5TransPills
              ? `<div class="struct-kv"><div class="struct-kv-label">M-5 / M-5t Successful Rigid-Body Transports (click to jump to release turn)</div><div class="kv-pills" style="margin-top:4px;margin-bottom:0">${m5TransPills}</div></div>`
              : ""
          }
        </div>
      `;
    }

    // 2. Skills mount & invocation statistics
    const sk = d.skill_stats || { enabled: false, mounted_count: 0, mounted: [], calls: [] };
    let skillsBodyHtml = "";
    if (!sk.enabled && (!sk.mounted || !sk.mounted.length) && (!sk.calls || !sk.calls.length)) {
      skillsBodyHtml = `<div class="muted-note">No skills mounted for this episode (skills disabled in Recipe and no <code>## Skills</code> section in System Prompt)</div>`;
    } else if (sk.calls && sk.calls.length) {
      const rows = sk.calls
        .map((c) => {
          const muted = c.doc_reads === 0 && c.script_runs === 0 ? "muted-row" : "";
          const rTurns = (c.read_turns || [])
            .map((ti) => `<span class="kv-pill ok" style="cursor:pointer" data-turn="${ti}">T${ti}</span>`)
            .join(" ");
          const sTurns = (c.script_turns || [])
            .map((ti) => `<span class="kv-pill warn" style="cursor:pointer" data-turn="${ti}">T${ti}</span>`)
            .join(" ");
          return `
            <tr class="${muted}">
              <td>
                <div class="mono"><b>${esc(c.name)}</b> ${c.mounted ? "" : `<span class="badge warn">Undeclared</span>`}</div>
                ${c.description ? `<div class="skill-desc">${esc(c.description)}</div>` : ""}
              </td>
              <td class="mono">${c.doc_reads} ${rTurns}</td>
              <td class="mono">${c.script_runs} ${sTurns}</td>
            </tr>
          `;
        })
        .join("");
      skillsBodyHtml = `
        <table class="skill-table">
          <thead>
            <tr>
              <th>Skill Name &amp; Description</th>
              <th>SKILL.md Reads</th>
              <th>Script Runs</th>
            </tr>
          </thead>
          <tbody>${rows}</tbody>
        </table>
      `;
    } else {
      skillsBodyHtml = `<div class="muted-note">Skills enabled in Recipe, but no skill entries were found in System Prompt or tool calls</div>`;
    }

    const anomaliesHtml = d.anomalies.length
      ? d.anomalies
          .map(
            (a) =>
              `<div class="anomaly-item ${esc(a.severity)}" data-turn="${a.turn}">${esc(a.label)}</div>`
          )
          .join("")
      : `<div class="muted-note">No anomalies detected</div>`;

    const longPrecHtml = d.long_precision_turns.length
      ? `<div class="kv-pills" style="margin-top:6px">` +
        d.long_precision_turns
          .map(
            (lp) =>
              `<span class="kv-pill warn jump-turn" style="cursor:pointer" data-turn="${lp.turn}">T${lp.turn}: ${(lp.dist_m * 100).toFixed(0)}cm/${lp.steps_used} steps</span>`
          )
          .join("") +
        `</div>`
      : "";

    box.innerHTML = `
      <div class="diag-grid">
        <div class="diag-stat">
          <b>${d.locate_valid} / ${d.locate_valid + d.locate_invalid}</b>
          <span>locate valid triangulation rate</span>
        </div>
        <div class="diag-stat">
          <b>${d.grasp_contact_true} / ${d.grasp_contact_true + d.grasp_contact_false}</b>
          <span>grasp contact rate (contact=true)</span>
        </div>
        <div class="diag-stat">
          <b>${app.calls} calls (${app.steps} steps)</b>
          <span>move(approach, 4cm/step)</span>
        </div>
        <div class="diag-stat">
          <b>${prec.calls} calls (${prec.steps} steps)</b>
          <span>move(precision, 1cm/step)</span>
        </div>
      </div>

      <div class="io-block">
        <div class="io-head">
          <span>Full Tool Call Inventory (incl. 0-count)</span>
          <span class="mono">Direct: ${inv.total_calls}${inv.relayed_total ? ` · Relayed: ${inv.relayed_total}` : ""} · Text-only: ${inv.text_only_turns || 0}</span>
        </div>
        ${toolGroupsHtml}
      </div>

      ${progDiagHtml}

      <div class="io-block">
        <div class="io-head">
          <span>Skills Mount &amp; Invocation Stats</span>
          <span class="badge ${sk.enabled ? "ok" : ""}">${sk.enabled ? `${sk.mounted_count} mounted` : "Not mounted"}</span>
        </div>
        ${skillsBodyHtml}
      </div>

      <div class="io-block ${d.long_precision_count > 5 ? "warn" : ""}">
        <div class="io-head"><span>Long-Range (&gt;8cm) Precision Move Detection</span><span>${d.long_precision_count} calls / ${d.long_precision_steps} steps</span></div>
        <div class="muted-note">Click a turn pill to jump to that slow move:</div>
        ${longPrecHtml || `<div class="muted-note" style="margin-top:4px">No long-range precision move waste</div>`}
      </div>

      <div class="io-block">
        <div class="io-head"><span>Anomalies / Truncations / Missed Grasps (${d.anomalies.length})</span><span>Click to jump</span></div>
        <div>${anomaliesHtml}</div>
      </div>
    `;

    box.querySelectorAll("[data-turn]").forEach((el) => {
      el.addEventListener("click", () => {
        selectTurn(Number(el.dataset.turn), "end");
      });
    });

    box.querySelectorAll(".tool-inv-cell.nonzero").forEach((el) => {
      el.addEventListener("click", () => {
        const toolName = el.dataset.filterTool;
        if (!toolName) return;
        const directCnt = Number(el.dataset.directCount || 0);
        const relayedCnt = Number(el.dataset.relayedCount || 0);
        const sel = $("stream-tool-filter");
        if (directCnt === 0 && relayedCnt > 0 && sel) {
          sel.value = "programs";
          $("stream-search").value = toolName;
        } else if (sel && Array.from(sel.options).some((o) => o.value === toolName)) {
          sel.value = toolName;
          $("stream-search").value = "";
        } else if (sel) {
          sel.value = "all";
          $("stream-search").value = toolName;
        }
        renderStreamList();
        const streamTab = document.querySelector('#inspector-tabs .tab[data-tab="stream"]');
        if (streamTab) streamTab.click();
      });
    });
  }

  // ---------- Playback Engine ----------
  function currentStepImagesReady() {
    const ep = state.episode;
    if (!ep) return true;
    const turn = ep.turns[state.turnIndex];
    for (const cam of CAMERAS) {
      let hash = null;
      if (state.camMode === "planner_in" && turn && turn.planner_input_views[cam]) {
        hash = turn.planner_input_views[cam].hash;
      } else {
        const st = ep.steps[state.stepIndex] || ep.steps[0];
        hash = st && st.views ? st.views[cam] : null;
      }
      if (!hash) continue;
      const img = getArtifactImage(ep.id, hash, "jpeg");
      if (img && !img._failed && !(img.complete && img.naturalWidth > 0)) {
        return false;
      }
    }
    return true;
  }

  function advancePlaybackFrame() {
    if (!state.playing || !state.episode) return stopPlayback();
    state.playWaitingForImages = false;
    state.playTimer = null;
    if (state.playLoopRange) {
      const { start, end } = state.playLoopRange;
      if (end <= start) return stopPlayback();
      const next = state.stepIndex + 1 > end ? start : state.stepIndex + 1;
      state.stepIndex = next;
      updateAllViews();
    } else if (state.playLoopTurn) {
      const t = state.episode.turns[state.turnIndex];
      if (!t || t.step_after <= t.step_before) return stopPlayback();
      const next = state.stepIndex + 1 > t.step_after ? t.step_before : state.stepIndex + 1;
      state.stepIndex = next;
      updateAllViews();
    } else {
      if (state.stepIndex >= state.episode.steps.length - 1) {
        return stopPlayback();
      }
      selectStep(state.stepIndex + 1);
    }
    state.playLastAdvanceTs = performance.now();
    scheduleNextPlaybackTick();
  }

  function scheduleNextPlaybackTick() {
    if (state.playTimer) {
      clearTimeout(state.playTimer);
      state.playTimer = null;
    }
    if (!state.playing || !state.episode) return;
    const intervalMs = Math.max(16, Math.round(1000 / state.fps));
    const elapsed = performance.now() - state.playLastAdvanceTs;
    const waitMs = Math.max(0, intervalMs - elapsed);
    if (currentStepImagesReady()) {
      state.playWaitingForImages = false;
      state.playTimer = setTimeout(advancePlaybackFrame, waitMs);
    } else {
      // Wait for current frame images to finish loading instead of outrunning the network
      state.playWaitingForImages = true;
      state.playTimer = setTimeout(advancePlaybackFrame, 2500);
    }
  }

  function maybeAdvancePlayback() {
    if (!state.playing || !state.playWaitingForImages) return;
    if (currentStepImagesReady()) {
      scheduleNextPlaybackTick();
    }
  }

  function stopPlayback() {
    state.playing = false;
    state.playLoopTurn = false;
    state.playLoopRange = null;
    state.playWaitingForImages = false;
    if (state.playTimer) {
      clearTimeout(state.playTimer);
      state.playTimer = null;
    }
    $("btn-play").textContent = "▶ Play";
    $("btn-play-turn").classList.remove("primary");
  }

  function startSubActionPlayback(startStep, endStep) {
    const ep = state.episode;
    if (!ep || endStep <= startStep) return;
    stopPlayback();
    state.playing = true;
    state.playLoopRange = { start: startStep, end: endStep };
    state.camMode = "live";
    syncCamModeButtons();
    state.stepIndex = startStep;
    $("btn-play").textContent = "⏸ Pause";
    updateAllViews();
    state.playLastAdvanceTs = performance.now();
    scheduleNextPlaybackTick();
  }

  function startPlayback(loopCurrentTurn = false) {
    const ep = state.episode;
    if (!ep) return;
    stopPlayback();
    state.playing = true;
    state.playLoopTurn = loopCurrentTurn;
    if (loopCurrentTurn) {
      state.camMode = "live";
      syncCamModeButtons();
      const t = ep.turns[state.turnIndex];
      if (t) state.stepIndex = t.step_before;
      $("btn-play-turn").classList.add("primary");
      updateAllViews();
    } else {
      if (state.stepIndex >= ep.steps.length - 1) state.stepIndex = 0;
      $("btn-play").textContent = "⏸ Pause";
    }
    state.playLastAdvanceTs = performance.now();
    scheduleNextPlaybackTick();
  }

  function syncCamModeButtons() {
    document.querySelectorAll("#cam-view-mode .seg").forEach((b) => {
      b.classList.toggle("active", b.dataset.mode === state.camMode);
    });
  }

  // ---------- Event Wiring ----------
  function bindEvents() {
    $("toggle-sidebar").addEventListener("click", () => {
      $("app-shell").classList.toggle("sidebar-collapsed");
      setTimeout(render3DWorkspace, 60);
    });

    $("path-form").addEventListener("submit", async (ev) => {
      ev.preventDefault();
      const val = $("path-input").value.trim();
      const msg = $("path-msg");
      if (!val) return;
      msg.hidden = false;
      msg.textContent = "Scanning directory…";
      const resp = await fetch("/api/roots", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ path: val }),
      });
      const data = await resp.json();
      if (!resp.ok || data.error) {
        msg.textContent = `Error: ${data.error || resp.status}`;
        return;
      }
      state.catalog = data.catalog;
      const addedIdx = state.catalog.batches.findIndex(
        (b) => b.path === data.added || b.episodes.some((e) => e.path === data.added)
      );
      if (addedIdx >= 0) state.batchIndex = addedIdx;
      renderBatchSelect();
      renderEpisodeList();
      msg.textContent = `Loaded: ${data.added}`;
      setTimeout(() => (msg.hidden = true), 3000);
      const b = state.catalog.batches[state.batchIndex];
      if (b && b.episodes[0]) loadEpisode(b.episodes[0].id);
    });

    $("batch-select").addEventListener("change", (ev) => {
      state.batchIndex = Number(ev.target.value);
      updateBatchSummary();
      renderEpisodeList();
      const b = state.catalog.batches[state.batchIndex];
      if (b && b.episodes[0]) loadEpisode(b.episodes[0].id);
    });

    const refreshBtn = $("btn-refresh-catalog");
    if (refreshBtn) {
      refreshBtn.addEventListener("click", async () => {
        const prevBatchPath = state.catalog?.batches?.[state.batchIndex]?.path;
        const resp = await fetch("/api/catalog");
        const data = await resp.json();
        state.catalog = data;
        if (prevBatchPath) {
          const idx = data.batches.findIndex((b) => b.path === prevBatchPath);
          state.batchIndex = idx >= 0 ? idx : 0;
        } else {
          state.batchIndex = 0;
        }
        renderBatchSelect();
        renderEpisodeList();
      });
    }

    document.querySelectorAll("#ep-filters .chip").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("#ep-filters .chip").forEach((x) => x.classList.remove("active"));
        btn.classList.add("active");
        state.epFilter = btn.dataset.filter;
        renderEpisodeList();
      });
    });

    // Transport controls
    $("btn-prev-turn").addEventListener("click", () => {
      stopPlayback();
      selectTurn(state.turnIndex - 1, "end");
    });
    $("btn-next-turn").addEventListener("click", () => {
      stopPlayback();
      selectTurn(state.turnIndex + 1, "end");
    });
    $("btn-step-back").addEventListener("click", () => {
      stopPlayback();
      selectStep(state.stepIndex - 1);
    });
    $("btn-step-fwd").addEventListener("click", () => {
      stopPlayback();
      selectStep(state.stepIndex + 1);
    });
    $("btn-play").addEventListener("click", () => {
      if (state.playing && !state.playLoopTurn) stopPlayback();
      else startPlayback(false);
    });
    $("btn-play-turn").addEventListener("click", () => {
      if (state.playing && state.playLoopTurn) stopPlayback();
      else startPlayback(true);
    });
    $("play-speed").addEventListener("change", (ev) => {
      state.fps = Number(ev.target.value);
      if (state.playing) startPlayback(state.playLoopTurn);
    });
    $("step-slider").addEventListener("input", (ev) => {
      stopPlayback();
      selectStep(Number(ev.target.value));
    });

    // Camera view mode & overlay
    document.querySelectorAll("#cam-view-mode .seg").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.camMode = btn.dataset.mode;
        syncCamModeButtons();
        renderCameras();
      });
    });
    $("chk-overlay").addEventListener("change", (ev) => {
      state.showOverlay = ev.target.checked;
      renderCameras();
    });

    // Camera pixel hover + click lightbox
    for (const cam of CAMERAS) {
      const canvas = $(`canvas-${cam}`);
      const hud = $(`hud-${cam}`);
      canvas.addEventListener("mousemove", (ev) => {
        const rect = canvas.getBoundingClientRect();
        const px = Math.max(0, Math.min(639, Math.round(((ev.clientX - rect.left) / rect.width) * 640)));
        const py = Math.max(0, Math.min(479, Math.round(((ev.clientY - rect.top) / rect.height) * 480)));
        hud.hidden = false;
        hud.textContent = `x=${px}, y=${py}`;
      });
      canvas.addEventListener("mouseleave", () => {
        hud.hidden = true;
      });
      canvas.addEventListener("click", () => {
        state.lightboxCam = cam;
        $("lightbox").hidden = false;
        renderLightbox();
      });
    }

    $("lightbox-canvas").addEventListener("mousemove", (ev) => {
      const rect = ev.currentTarget.getBoundingClientRect();
      const px = Math.max(0, Math.min(639, Math.round(((ev.clientX - rect.left) / rect.width) * 640)));
      const py = Math.max(0, Math.min(479, Math.round(((ev.clientY - rect.top) / rect.height) * 480)));
      $("lightbox-pixel").textContent = `Pixel: x=${px}, y=${py}`;
    });
    $("lightbox-close").addEventListener("click", () => {
      state.lightboxCam = null;
      $("lightbox").hidden = true;
    });
    $("lightbox").addEventListener("click", (ev) => {
      if (ev.target === $("lightbox")) {
        state.lightboxCam = null;
        $("lightbox").hidden = true;
      }
    });

    // 3D Orbit & Presets
    const c3d = $("canvas-3d");
    c3d.addEventListener("mousedown", (ev) => {
      state.view3d.dragging = true;
      state.view3d.lastX = ev.clientX;
      state.view3d.lastY = ev.clientY;
    });
    window.addEventListener("mousemove", (ev) => {
      if (!state.view3d.dragging) return;
      const dx = ev.clientX - state.view3d.lastX;
      const dy = ev.clientY - state.view3d.lastY;
      state.view3d.lastX = ev.clientX;
      state.view3d.lastY = ev.clientY;
      state.view3d.yaw += dx * 0.008;
      state.view3d.pitch = Math.max(0.05, Math.min(1.55, state.view3d.pitch + dy * 0.008));
      render3DWorkspace();
    });
    window.addEventListener("mouseup", () => {
      state.view3d.dragging = false;
    });
    c3d.addEventListener(
      "wheel",
      (ev) => {
        ev.preventDefault();
        const factor = ev.deltaY < 0 ? 1.08 : 0.92;
        state.view3d.zoom = Math.max(0.5, Math.min(3.0, state.view3d.zoom * factor));
        render3DWorkspace();
      },
      { passive: false }
    );

    document.querySelectorAll("#view3d-presets .seg").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("#view3d-presets .seg").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        const p = btn.dataset.preset;
        if (p === "iso") Object.assign(state.view3d, { yaw: -0.68, pitch: 0.56, zoom: 1.05 });
        else if (p === "top") Object.assign(state.view3d, { yaw: 0.0, pitch: 1.54, zoom: 1.15 });
        else if (p === "front") Object.assign(state.view3d, { yaw: 0.0, pitch: 0.12, zoom: 1.12 });
        else if (p === "side") Object.assign(state.view3d, { yaw: -1.57, pitch: 0.15, zoom: 1.12 });
        render3DWorkspace();
      });
    });

    // Wide / Fullscreen Inspector Reading Mode
    const setWideMode = (enabled) => {
      state.wideInspector = Boolean(enabled);
      const panel = $("inspector-panel");
      const backdrop = $("inspector-backdrop");
      const btnHead = $("btn-wide-inspector");
      const btnCtx = $("btn-wide-ctx");
      if (panel) panel.classList.toggle("wide-mode", state.wideInspector);
      if (backdrop) backdrop.hidden = !state.wideInspector;
      if (btnHead) {
        btnHead.classList.toggle("active", state.wideInspector);
        btnHead.textContent = state.wideInspector ? "✕ Exit Wide" : "⛶ Wide View";
      }
      if (btnCtx) {
        btnCtx.classList.toggle("active", state.wideInspector);
        btnCtx.textContent = state.wideInspector ? "✕ Exit Wide" : "⛶ Wide View";
      }
    };
    const wideHeadBtn = $("btn-wide-inspector");
    if (wideHeadBtn) wideHeadBtn.addEventListener("click", () => setWideMode(!state.wideInspector));
    const wideCtxBtn = $("btn-wide-ctx");
    if (wideCtxBtn) wideCtxBtn.addEventListener("click", () => setWideMode(!state.wideInspector));
    const backdropEl = $("inspector-backdrop");
    if (backdropEl) backdropEl.addEventListener("click", () => setWideMode(false));

    const mdToggleBtn = $("btn-md-toggle");
    if (mdToggleBtn) {
      mdToggleBtn.addEventListener("click", () => {
        state.ctxMarkdownMode = !state.ctxMarkdownMode;
        renderContextTab();
      });
    }

    // Right Tabs
    document.querySelectorAll("#inspector-tabs .tab").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("#inspector-tabs .tab").forEach((b) => b.classList.remove("active"));
        document.querySelectorAll(".tab-content").forEach((c) => c.classList.remove("active"));
        btn.classList.add("active");
        state.activeTab = btn.dataset.tab;
        $(`tab-${state.activeTab}`).classList.add("active");
        if (state.activeTab === "context") renderContextTab();
      });
    });

    document.querySelectorAll("#ctx-subtabs .chip").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("#ctx-subtabs .chip").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.ctxSubtab = btn.dataset.ctx;
        renderContextTab();
      });
    });

    $("stream-search").addEventListener("input", renderStreamList);
    $("stream-tool-filter").addEventListener("change", renderStreamList);

    // Keyboard shortcuts
    window.addEventListener("keydown", (ev) => {
      if (ev.key === "Escape") {
        if (state.lightboxCam) {
          state.lightboxCam = null;
          $("lightbox").hidden = true;
          return;
        }
        if (state.wideInspector) {
          setWideMode(false);
          return;
        }
      }
      if (["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement?.tagName)) return;
      if (ev.key === " ") {
        ev.preventDefault();
        if (state.playing) stopPlayback();
        else startPlayback(false);
      } else if (ev.key === "ArrowLeft") {
        ev.preventDefault();
        stopPlayback();
        selectStep(state.stepIndex - 1);
      } else if (ev.key === "ArrowRight") {
        ev.preventDefault();
        stopPlayback();
        selectStep(state.stepIndex + 1);
      } else if (ev.key === "[") {
        ev.preventDefault();
        stopPlayback();
        selectTurn(state.turnIndex - 1, "end");
      } else if (ev.key === "]") {
        ev.preventDefault();
        stopPlayback();
        selectTurn(state.turnIndex + 1, "end");
      }
    });
  }

  bindEvents();
  loadCatalog();
})();
