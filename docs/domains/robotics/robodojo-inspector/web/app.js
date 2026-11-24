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
    bash: "#f472b6",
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
    playing: false,
    playLoopTurn: false,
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
    box.innerHTML = `
      <div><b>${b.success_count}/${b.episode_count}</b><span>成功回合</span></div>
      <div><b>${b.mean_score !== null ? b.mean_score.toFixed(3) : "—"}</b><span>平均原生分</span></div>
      <div><b>${b.total_credits || "—"}</b><span>总 Credits</span></div>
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
      listEl.innerHTML = `<div class="empty-hint">未发现任何轨迹，请在上方输入目录路径加载</div>`;
      return;
    }
    const filtered = batch.episodes.filter((ep) => {
      if (state.epFilter === "all") return true;
      return classifyEpFailure(ep) === state.epFilter;
    });

    if (!filtered.length) {
      listEl.innerHTML = `<div class="empty-hint">当前筛选条件下无回合</div>`;
      return;
    }

    listEl.innerHTML = filtered
      .map((ep) => {
        const sc = typeof ep.score === "number" ? ep.score : null;
        const scCls = sc === 1 ? "ok" : sc && sc > 0 ? "part" : "zero";
        const activeCls = state.episode && state.episode.id === ep.id ? "active" : "";
        const termShort = (ep.terminal_reason || ep.outcome || "")
          .replace("driver_stop:completed", "早停(无finish)")
          .replace("native_step_limit", "步数用尽")
          .replace("task_success", "任务成功");
        return `
          <div class="ep-item ${activeCls}" data-ep-id="${esc(ep.id)}">
            <div class="ep-item-top">
              <span>${esc(ep.name)}</span>
              <span class="ep-score-pill ${scCls}">${sc !== null ? sc.toFixed(2) : "—"}</span>
            </div>
            <div class="ep-item-sub">
              <span>${esc(termShort)}</span>
              <span class="mono">${ep.turns ?? "?"}轮 · ${ep.policy_steps ?? "?"}步</span>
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
    $("ep-title").textContent = "正在加载回合数据…";
    const resp = await fetch(`/api/episode?id=${encodeURIComponent(epId)}`);
    const data = await resp.json();
    if (!resp.ok || data.error) {
      $("ep-title").textContent = `加载失败: ${data.error || resp.status}`;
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

  function updateAllViews() {
    const ep = state.episode;
    if (!ep) return;
    $("step-slider").value = state.stepIndex;
    const curTurn = ep.turns[state.turnIndex];
    const toolLabel = curTurn ? curTurn.primary_tool : "—";
    $("step-readout").textContent =
      `Step ${state.stepIndex} / ${ep.steps.length - 1} · Turn ${state.turnIndex}/${ep.turns.length - 1} (${toolLabel})`;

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
    $("ep-kpis").innerHTML = `
      <span>模型<b>${esc(m.model || "—")}</b></span>
      <span>Agent<b>${esc(m.agent)}</b></span>
      <span>轮数<b>${m.turn_count}</b></span>
      <span>控制步<b>${m.policy_steps}/${m.max_episode_steps}</b></span>
      <span>墙钟<b>${m.wall_s !== null ? m.wall_s + "s" : "—"}</b></span>
      <span>Tokens<b>${totM} (缓存 ${cachePct})</b></span>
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
    if (t.primary_tool === "locate" && rc.valid === false) return true;
    if (t.primary_tool === "grasp") {
      const arms = rc.arms || {};
      return Object.values(arms).some((a) => a && a.contact === false);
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
        const sum = t.tool_calls[0] ? t.tool_calls[0].summary : "纯文本输出 (无工具调用)";
        const sr = t.receipt && t.receipt.stop_reason ? ` → ${t.receipt.stop_reason}` : "";
        return `<div class="tape-cell ${warn}" data-turn="${t.index}" style="background:${bg}" title="Turn ${t.index} [Step ${t.step_before}→${t.step_after}]: ${esc(sum)}${esc(sr)}"></div>`;
      })
      .join("");
    tape.querySelectorAll(".tape-cell").forEach((el) => {
      el.addEventListener("click", () => selectTurn(Number(el.dataset.turn), "end"));
    });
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
            ? `<span class="mini-tag stale" title="该腕部图像来自早期 step ${stepForCam}，落后于本轮决策时刻 step ${turn.step_before}">旧图(STALE)</span>`
            : `<span class="mini-tag fresh">最新输入</span>`
        );
      } else if (isReturned) {
        tags.push(`<span class="mini-tag fresh">本轮返回</span>`);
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
      ctx.fillText("缓冲中…", 564, 23);
      ctx.restore();
    } else {
      ctx.fillStyle = "#090d16";
      ctx.fillRect(0, 0, 640, 480);
      ctx.fillStyle = "#64748b";
      ctx.font = "14px sans-serif";
      ctx.fillText(hash ? "加载相机图像中…" : "该步无此视角图像", 250, 240);
    }

    if (!state.showOverlay || !turn) return;

    // 1. Locate marks & epipolar geometry
    const loc = state.camMode === "planner_in" ? turn.planner_locate_seen : turn.locate_overlay;
    if (loc && Array.isArray(loc.points)) {
      const locStepObj = ep.steps[loc.step] || camStepObj;
      if (loc.points.length === 2 && loc.points[1].camera === cam && locStepObj.cameras) {
        const c1 = locStepObj.cameras[loc.points[0].camera];
        const c2 = locStepObj.cameras[cam];
        const epi = computeEpipolarPolyline([loc.points[0].x, loc.points[0].y], c1, c2);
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

      loc.points.forEach((pt, idx) => {
        if (pt.camera === cam) {
          drawCrosshair(
            ctx,
            pt.x,
            pt.y,
            idx === 0 ? "#38bdf8" : "#fb923c",
            `mark#${idx + 1} (${pt.x},${pt.y})`,
            "cross"
          );
        }
      });

      if (loc.suggestion && loc.suggestion.camera === cam) {
        drawCrosshair(
          ctx,
          loc.suggestion.x,
          loc.suggestion.y,
          "#fbbf24",
          `极线建议 (${loc.suggestion.x},${loc.suggestion.y})`,
          "diamond"
        );
      }
      if (loc.valid && Array.isArray(loc.point_3d) && camCalib) {
        const uv = projectWorldToPixel(loc.point_3d, camCalib);
        if (uv) {
          drawCrosshair(ctx, uv[0], uv[1], "#34d399", `3D [${loc.point_3d.map((x) => x.toFixed(2)).join(",")}]`, "target");
        }
      }
    }

    // 2. Project active move target poses & current turn grasp-site trail onto cameras
    if (camCalib && state.camMode === "live") {
      if (turn.primary_tool === "move" && turn.tool_calls[0]) {
        const tgts = turn.tool_calls[0].args.targets || [];
        // Draw motion trail across [step_before .. step_after]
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
                `目标(${arm[0].toUpperCase()})`,
                "target"
              );
            }
          }
        }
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
        ? "显示 Planner 生成本轮 Tool Call 时上下文里的真实输入图像（标黄表示旧帧未刷新）"
        : "显示当前仿真控制步实测画面 · 悬停读取像素坐标，点击图像放大";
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
    const rcArms = (turn && turn.receipt && turn.receipt.arms) || {};

    $("step-score-pill").textContent = `当前步原生分: ${(stepObj.score ?? 0).toFixed(2)}`;

    $("arm-cards").innerHTML = ["left", "right"]
      .map((arm) => {
        const a = stepObj.arms?.[arm] || {};
        const ra = rcArms[arm] || {};
        const sp = a.site_pos ? a.site_pos.map((v) => v.toFixed(3)).join(", ") : "—";
        const op = typeof a.opening_m === "number" ? a.opening_m : 0.088;
        const pct = Math.min(100, Math.max(0, (op / 0.088) * 100));

        let extraBadges = "";
        if (typeof ra.pose_reached === "boolean") {
          extraBadges += `<span class="mini-tag ${ra.pose_reached ? "fresh" : "stale"}">${ra.pose_reached ? "到位" : "未到位"}</span> `;
        }
        if (typeof ra.contact === "boolean") {
          extraBadges += `<span class="mini-tag ${ra.contact ? "fresh" : "stale"}">contact=${ra.contact}</span>`;
        }
        const errLine =
          ra.position_error_m !== undefined
            ? `<div>本轮误差: Δpos=${(ra.position_error_m * 1000).toFixed(1)} mm · Δori=${fmtNum(ra.orientation_error_rad, 3)} rad</div>`
            : "";

        return `
          <div class="arm-card">
            <div class="arm-card-head">
              <span class="arm-name ${arm}">${arm.toUpperCase()} ARM (${arm === "left" ? "左臂" : "右臂"})</span>
              <span>${extraBadges}</span>
            </div>
            <div class="arm-kv">
              <div>抓取点 (xyz): [${sp}] m</div>
              ${errLine}
            </div>
            <div class="grip-meter" title="红色竖线为 4mm (0.004m) contact 判定阈值">
              <div class="grip-fill" style="width:${pct.toFixed(1)}%"></div>
              <div class="grip-thresh"></div>
            </div>
            <div class="grip-caption">
              <span>闭合 0mm (4mm阈值)</span>
              <span>开口: ${(op * 1000).toFixed(1)} mm</span>
              <span>全开 88mm</span>
            </div>
          </div>
        `;
      })
      .join("");
  }

  // ---------- Right Inspector Tabs ----------
  function renderTurnInspector() {
    const ep = state.episode;
    const box = $("tab-turn");
    if (!ep || !ep.turns.length) {
      box.innerHTML = `<div class="empty-hint">无轮次数据</div>`;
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
          <span>1. Planner 决策输入上下文 (Turn ${t.index})</span>
          <span class="mono">Step ${t.step_before}</span>
        </div>
        <div class="kv-pills">
          <span class="kv-pill">消息数: ${t.context_stats.message_count}</span>
          <span class="kv-pill">历史图像累计: ${t.context_stats.images_in_context} 张</span>
          <span class="kv-pill">Prompt: ${totIn.toLocaleString()} tok (缓存 ${cachePct}%)</span>
          <span class="kv-pill">Output: ${t.usage.output} tok</span>
          ${
            staleList.length
              ? `<span class="kv-pill warn" title="点击上方『Planner 决策输入图』查看具体旧帧">旧腕部图: ${staleList.join(", ")}</span>`
              : `<span class="kv-pill ok">三路相机均为最新</span>`
          }
        </div>
      </div>
    `;

    // 2. Planner Output (Text / Reasoning / Tool Calls)
    const tcsHtml = t.tool_calls.length
      ? t.tool_calls
          .map(
            (tc) => `
            <div style="margin-bottom:6px">
              <div class="kv-pills">
                <span class="kv-pill ok">Tool: ${esc(tc.name)}</span>
                <span class="kv-pill">${esc(tc.summary)}</span>
              </div>
              <pre class="code-box">${esc(JSON.stringify(tc.args, null, 2))}</pre>
            </div>
          `
          )
          .join("")
      : `<div class="kv-pills"><span class="kv-pill bad">无工具调用 (纯文本输出 → 在 Pi 单次模式下直接结束回合!)</span></div>`;

    const textHtml = t.assistant_text
      ? `<div class="prose-box" style="margin-bottom:8px">${esc(t.assistant_text)}</div>`
      : "";
    const reasonHtml = t.reasoning_content
      ? `<details style="margin-bottom:8px"><summary class="muted-note" style="cursor:pointer">展开思维链 (Reasoning)</summary><pre class="code-box">${esc(t.reasoning_content)}</pre></details>`
      : "";

    const outBlock = `
      <div class="io-block ${t.tool_calls.length === 0 ? "warn" : ""}">
        <div class="io-head">
          <span>2. Agent 下发指令 &amp; Tool Call</span>
          <span class="mono">${esc(t.finish_reason || "")}</span>
        </div>
        ${reasonHtml}
        ${textHtml}
        ${tcsHtml}
      </div>
    `;

    // 3. Environment / Harness Receipt
    const pills = [];
    if (rc.stop_reason) {
      const badSr = rc.stop_reason === "unreachable" || rc.stop_reason === "stalled";
      const warnSr = rc.stop_reason === "max_steps";
      pills.push(`<span class="kv-pill ${badSr ? "bad" : warnSr ? "warn" : "ok"}">stop: ${esc(rc.stop_reason)}</span>`);
    }
    pills.push(`<span class="kv-pill">耗步: ${t.steps_used} (${t.step_before}→${t.step_after})</span>`);
    if (rc.valid !== undefined) {
      pills.push(`<span class="kv-pill ${rc.valid ? "ok" : "bad"}">locate valid: ${rc.valid}</span>`);
    }
    if (rc.steps_remaining !== undefined) {
      pills.push(`<span class="kv-pill">剩余步数: ${rc.steps_remaining}</span>`);
    }
    if (rc.seconds_remaining !== undefined) {
      pills.push(`<span class="kv-pill">剩余墙钟: ${rc.seconds_remaining}s</span>`);
    }
    if (t.returned_cameras.length) {
      pills.push(`<span class="kv-pill ok">返回相机: ${t.returned_cameras.join(", ")}</span>`);
    }

    const rcBlock = `
      <div class="io-block ${warn ? "warn" : "good"}">
        <div class="io-head">
          <span>3. Harness 执行结果与观测回执</span>
          <span class="mono">Step ${t.step_after}</span>
        </div>
        <div class="kv-pills">${pills.join("")}</div>
        ${rc.error ? `<div class="prose-box" style="color:var(--red);margin-bottom:6px">${esc(rc.error)}</div>` : ""}
        <pre class="code-box">${esc(
          Object.keys(rc).length ? JSON.stringify(rc, null, 2) : t.observation_raw || "(本轮未执行环境步)"
        )}</pre>
      </div>
    `;

    // Final text & Official Evaluation summary if on last turn
    let finalBlock = "";
    if (t.index === ep.turns.length - 1 && (ep.meta.final_text || ep.meta.score_tiers.length)) {
      const tiersHtml = (ep.meta.score_tiers || [])
        .map(
          (st) =>
            `<span class="kv-pill ${st.achieved ? "ok" : "bad"}">Tier ${st.score}: ${st.achieved ? "✓ 达成" : "✗ 未达成"} (${esc(st.label || st.name || "")})</span>`
        )
        .join("");
      finalBlock = `
        <div class="io-block">
          <div class="io-head"><span>回合结束总结 &amp; 官方评分档</span><span>Score ${fmtNum(ep.meta.native_score, 2)}</span></div>
          ${tiersHtml ? `<div class="kv-pills">${tiersHtml}</div>` : ""}
          ${ep.meta.final_text ? `<div class="prose-box">${esc(ep.meta.final_text)}</div>` : ""}
        </div>
      `;
    }

    box.innerHTML = ctxBlock + outBlock + rcBlock + finalBlock;
  }

  function renderStreamList() {
    const ep = state.episode;
    if (!ep) return;
    const q = $("stream-search").value.trim().toLowerCase();
    const tf = $("stream-tool-filter").value;

    const rows = ep.turns.filter((t) => {
      if (tf === "issues" && !isTurnWarn(t)) return false;
      if (tf !== "all" && tf !== "issues" && t.primary_tool !== tf) return false;
      if (!q) return true;
      const hay = `${t.index} ${t.primary_tool} ${JSON.stringify(t.tool_calls)} ${t.observation_raw} ${t.assistant_text}`.toLowerCase();
      return hay.includes(q);
    });

    $("stream-list").innerHTML = rows
      .map((t) => {
        const sum = t.tool_calls[0] ? t.tool_calls[0].summary : "text_only (无工具调用)";
        const rc = t.receipt || {};
        const tag =
          rc.stop_reason ||
          (rc.valid !== undefined ? `valid=${rc.valid}` : "") ||
          (rc.error ? "error" : "");
        const warnCls = isTurnWarn(t) ? "style='border-left:3px solid var(--red)'" : "";
        const active = t.index === state.turnIndex ? "active" : "";
        return `
          <div class="stream-row ${active}" data-turn="${t.index}" ${warnCls}>
            <div class="stream-row-top">
              <span><b>#${t.index}</b> ${esc(sum)}</span>
              <span>${esc(tag)} · ${t.steps_used}步</span>
            </div>
            <div class="stream-row-sub">
              Step ${t.step_before}→${t.step_after} · 剩 ${rc.steps_remaining ?? "—"} 步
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

  async function renderContextTab() {
    const ep = state.episode;
    const body = $("ctx-body");
    if (!ep) return;
    const p = ep.prompts || {};

    if (state.ctxSubtab === "task") {
      body.innerHTML = `<pre class="code-box" style="max-height:none">${esc(p.context_md || p.task_prompt || "无任务描述")}</pre>`;
    } else if (state.ctxSubtab === "sys") {
      body.innerHTML = `<pre class="code-box" style="max-height:none">${esc(p.system_prompt || "无系统提示词")}</pre>`;
    } else if (state.ctxSubtab === "recipe") {
      body.innerHTML = `
        <div class="io-block" style="margin-bottom:8px">
          <div class="io-head"><span>source.txt (代码版本)</span></div>
          <pre class="code-box">${esc(p.source_txt || "未记录")}</pre>
        </div>
        <div class="io-block">
          <div class="io-head"><span>recipe.yaml (实际运行配方)</span></div>
          <pre class="code-box" style="max-height:none">${esc(p.recipe_yaml || "未记录")}</pre>
        </div>
      `;
    } else if (state.ctxSubtab === "messages") {
      const key = `${ep.id}:${state.turnIndex}`;
      body.innerHTML = `<div class="empty-hint">正在读取 Turn ${state.turnIndex} 的完整请求消息栈…</div>`;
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
      body.innerHTML = `
        <div class="kv-pills" style="margin-bottom:8px">
          <span class="kv-pill">Turn ${ctxData.turn_index}</span>
          <span class="kv-pill">总消息数: ${ctxData.message_count}</span>
          <span class="kv-pill ok">上下文累计图像: ${ctxData.image_block_count} 张</span>
        </div>
        ${ctxData.messages
          .map((m) => {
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
                          <img loading="lazy" src="/api/artifact?id=${encodeURIComponent(ep.id)}&hash=${encodeURIComponent(im.hash)}" alt="${esc(im.label)}" />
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
          })
          .join("")}
      `;
    }
  }

  function renderDiagnosticsTab() {
    const ep = state.episode;
    const box = $("tab-diag");
    if (!ep) return;
    const d = ep.diagnostics;
    const app = d.move_profiles.approach || { calls: 0, steps: 0 };
    const prec = d.move_profiles.precision || { calls: 0, steps: 0 };

    const toolRows = Object.entries(d.tool_counts)
      .map(([k, v]) => `<span class="kv-pill">${esc(k)}: ${v}</span>`)
      .join("");

    const anomaliesHtml = d.anomalies.length
      ? d.anomalies
          .map(
            (a) =>
              `<div class="anomaly-item ${esc(a.severity)}" data-turn="${a.turn}">${esc(a.label)}</div>`
          )
          .join("")
      : `<div class="muted-note">未检测到异常事件</div>`;

    const longPrecHtml = d.long_precision_turns.length
      ? `<div class="kv-pills" style="margin-top:6px">` +
        d.long_precision_turns
          .map(
            (lp) =>
              `<span class="kv-pill warn jump-turn" style="cursor:pointer" data-turn="${lp.turn}">T${lp.turn}: ${(lp.dist_m * 100).toFixed(0)}cm/${lp.steps_used}步</span>`
          )
          .join("") +
        `</div>`
      : "";

    box.innerHTML = `
      <div class="diag-grid">
        <div class="diag-stat">
          <b>${d.locate_valid} / ${d.locate_valid + d.locate_invalid}</b>
          <span>locate 单次三角化有效率</span>
        </div>
        <div class="diag-stat">
          <b>${d.grasp_contact_true} / ${d.grasp_contact_true + d.grasp_contact_false}</b>
          <span>grasp 接触率 (contact=true)</span>
        </div>
        <div class="diag-stat">
          <b>${app.calls} 次 (${app.steps} 步)</b>
          <span>move(approach, 4cm/步)</span>
        </div>
        <div class="diag-stat">
          <b>${prec.calls} 次 (${prec.steps} 步)</b>
          <span>move(precision, 1cm/步)</span>
        </div>
      </div>

      <div class="io-block ${d.long_precision_count > 5 ? "warn" : ""}">
        <div class="io-head"><span>长距离 (>8cm) precision 慢速搬运检测</span><span>${d.long_precision_count} 次 / 共 ${d.long_precision_steps} 步</span></div>
        <div class="muted-note">点击轮次标签可直接跳转到对应慢速搬运动作：</div>
        ${longPrecHtml || `<div class="muted-note" style="margin-top:4px">无长距离 precision 浪费</div>`}
      </div>

      <div class="io-block">
        <div class="io-head"><span>工具调用分布</span></div>
        <div class="kv-pills">${toolRows}</div>
      </div>

      <div class="io-block">
        <div class="io-head"><span>关键异常 / 截断 / 无接触事件 (${d.anomalies.length})</span><span>点击跳转</span></div>
        <div>${anomaliesHtml}</div>
      </div>
    `;

    box.querySelectorAll("[data-turn]").forEach((el) => {
      el.addEventListener("click", () => {
        selectTurn(Number(el.dataset.turn), "end");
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
    if (state.playLoopTurn) {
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
    state.playWaitingForImages = false;
    if (state.playTimer) {
      clearTimeout(state.playTimer);
      state.playTimer = null;
    }
    $("btn-play").textContent = "▶ 播放";
    $("btn-play-turn").classList.remove("primary");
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
      $("btn-play").textContent = "⏸ 暂停";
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
      msg.textContent = "正在扫描目录…";
      const resp = await fetch("/api/roots", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ path: val }),
      });
      const data = await resp.json();
      if (!resp.ok || data.error) {
        msg.textContent = `错误: ${data.error || resp.status}`;
        return;
      }
      state.catalog = data.catalog;
      const addedIdx = state.catalog.batches.findIndex(
        (b) => b.path === data.added || b.episodes.some((e) => e.path === data.added)
      );
      if (addedIdx >= 0) state.batchIndex = addedIdx;
      renderBatchSelect();
      renderEpisodeList();
      msg.textContent = `已加载: ${data.added}`;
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
      $("lightbox-pixel").textContent = `像素坐标: x=${px}, y=${py}`;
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
      if (["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement?.tagName)) return;
      if (ev.key === "Escape" && state.lightboxCam) {
        state.lightboxCam = null;
        $("lightbox").hidden = true;
      } else if (ev.key === " ") {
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
