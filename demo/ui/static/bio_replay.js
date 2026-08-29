"use strict";

(() => {
  const root = document.querySelector("[data-bio-replay]");
  const source = document.querySelector("#bio-replay-data");
  if (!root || !source) return;
  const payload = JSON.parse(source.textContent);
  const rounds = payload.rounds;
  const baseline = Number.isFinite(payload.baseline_recall_at_budget)
    ? payload.baseline_recall_at_budget : null;
  if (!Array.isArray(rounds) || rounds.length === 0) return;

  const fields = Object.fromEntries(
    [...root.querySelectorAll("[data-bio-field]")].map((node) => [node.dataset.bioField, node]),
  );
  const genes = [...root.querySelectorAll("[data-bio-gene]")];
  const timeline = [...root.querySelectorAll("[data-bio-frame]")];
  const play = root.querySelector("[data-bio-play]");
  const stage = root.querySelector(".bio-replay-stage");
  const perturbPanel = root.querySelector("[data-bio-perturb-panel]");
  const cell = root.querySelector("[data-bio-cell-response]");
  const pathway = root.querySelector("[data-bio-pathway-response]");
  const effectBar = root.querySelector("[data-bio-effect-bar]");
  const curve = root.querySelector("[data-bio-curve]");
  const slider = root.querySelector("[data-bio-slider]");
  const locusEffect = root.querySelector("[data-bio-locus-effect]");
  const locusExons = root.querySelector("[data-bio-locus-exons]");
  const locusDirection = root.querySelector("[data-bio-locus-direction]");
  const matrixCells = [...root.querySelectorAll("[data-bio-response-matrix] i")];
  const selectedEffects = rounds.map((round) => {
    const selectedGene = round.genes[0];
    return (round.proposal_effects ?? []).find((item) => item.gene === selectedGene)?.effect;
  }).filter(Number.isFinite).map(Math.abs);
  const minAbsEffect = selectedEffects.length ? Math.min(...selectedEffects) : 0;
  const maxAbsEffect = selectedEffects.length ? Math.max(...selectedEffects) : 0.0001;
  let index = 0;
  let renderedIndex = -1;
  let timer = null;

  function metric(round, name) {
    const value = round.metrics?.[name];
    return Number.isFinite(value) ? value : null;
  }

  function formatScore(value) {
    return value === null ? "—" : value.toFixed(3);
  }

  function relativeStrength(effect) {
    if (!Number.isFinite(effect)) return 0;
    const spread = maxAbsEffect - minAbsEffect;
    return spread > 0.000001 ? (Math.abs(effect) - minAbsEffect) / spread : 0.5;
  }

  function ensureLocusExonSlots(count) {
    while (locusExons.children.length < count) {
      const slot = document.createElementNS("http://www.w3.org/2000/svg", "rect");
      slot.setAttribute("x", "110");
      slot.setAttribute("y", "49");
      slot.setAttribute("width", "0");
      slot.setAttribute("height", "20");
      slot.setAttribute("rx", "1.5");
      locusExons.append(slot);
    }
    return [...locusExons.children];
  }

  function renderLocus(locus) {
    const locusStart = Number(locus?.transcript_start);
    const locusEnd = Number(locus?.transcript_end);
    const locusSpan = locusEnd - locusStart;
    const exons = Array.isArray(locus?.exons) ? locus.exons : [];
    const validLocus = Number.isFinite(locusSpan) && locusSpan > 0 && exons.length > 0;
    const slots = ensureLocusExonSlots(exons.length);
    slots.forEach((slot, slotIndex) => {
      const exon = validLocus ? exons[slotIndex] : null;
      if (!exon) {
        slot.setAttribute("x", "110");
        slot.setAttribute("width", "0");
        slot.classList.remove("visible");
        return;
      }
      const start = 25 + 174 * (Number(exon.start) - locusStart) / locusSpan;
      const rawWidth = 174 * (Number(exon.end) - Number(exon.start) + 1) / locusSpan;
      slot.setAttribute("x", start.toFixed(2));
      slot.setAttribute("width", Math.max(2.5, rawWidth).toFixed(2));
      slot.classList.add("visible");
    });
    const negativeStrand = validLocus && locus.strand === -1;
    locusDirection.classList.toggle("reverse", negativeStrand);
    fields.locusLeft.textContent = negativeStrand ? "3′" : "5′";
    fields.locusRight.textContent = negativeStrand ? "5′" : "3′";
    fields.locusCoordinate.textContent = validLocus
      ? `${locus.assembly} · chr${locus.chromosome}:${locusStart.toLocaleString()}–${locusEnd.toLocaleString()} · ${negativeStrand ? "−" : "+"}`
      : "ENSEMBL LOCUS UNAVAILABLE";
  }

  function restartStepAnimation() {
    stage.classList.remove("animate-step");
    void stage.offsetWidth;
    stage.classList.add("animate-step");
  }

  function drawCurve() {
    const left = 28;
    const top = 14;
    const plotWidth = 376;
    const plotHeight = 112;
    const step = plotWidth / Math.max(1, rounds.length - 1);
    const point = (round, name, roundIndex) => {
      const value = metric(round, name) ?? 0;
      return [left + roundIndex * step, top + (1 - value) * plotHeight];
    };
    const budget = rounds.map((round, roundIndex) => point(round, "recall_at_budget", roundIndex));
    const fdr = rounds.map((round, roundIndex) => point(round, "recall_at_fdr", roundIndex));
    const polyline = (points, className) => `<polyline class="${className}"
      points="${points.map(([x, y]) => `${x.toFixed(1)},${y.toFixed(1)}`).join(" ")}"/>`;
    const grid = [0, 0.5, 1].map((value) => {
      const y = top + (1 - value) * plotHeight;
      return `<line class="axis" x1="${left}" x2="${left + plotWidth}" y1="${y}" y2="${y}"/>
        <text x="2" y="${y + 3}">${value.toFixed(1)}</text>`;
    }).join("");
    const dots = budget.map(([x, y], roundIndex) => `<circle class="budget-dot
      ${roundIndex === index ? "active" : ""}" data-bio-curve-frame="${roundIndex}"
      cx="${x}" cy="${y}" r="${roundIndex === index ? 5 : 3.5}"/>`).join("");
    const labels = rounds.map((round, roundIndex) => {
      const x = left + roundIndex * step;
      return `<text x="${x}" y="145" text-anchor="middle">${round.round === 0 ? "S" : round.round}</text>`;
    }).join("");
    const baselineLine = baseline === null ? "" : (() => {
      const y = top + (1 - baseline) * plotHeight;
      return `<line class="baseline-line" x1="${left}" x2="${left + plotWidth}"
        y1="${y}" y2="${y}"/><text class="baseline-label" x="${left + plotWidth - 2}"
        y="${y - 5}" text-anchor="end">VC ${baseline.toFixed(3)}</text>`;
    })();
    curve.innerHTML = `${grid}${baselineLine}${polyline(budget, "budget-line")}${polyline(fdr, "fdr-line")}${dots}${labels}`;
    curve.querySelectorAll("[data-bio-curve-frame]").forEach((node) => {
      node.addEventListener("click", () => show(Number(node.dataset.bioCurveFrame)));
    });
  }

  function show(next) {
    const nextIndex = Math.max(0, Math.min(rounds.length - 1, next));
    if (nextIndex === renderedIndex) return;
    index = nextIndex;
    renderedIndex = index;
    const round = rounds[index];
    fields.round.textContent = round.round === 0 ? "SEED" : `ROUND ${round.round}`;
    fields.scrub.textContent = `${round.round === 0 ? "SEED" : `ROUND ${round.round}`} / ${String(rounds.length - 1).padStart(2, "0")}`;
    fields.total.textContent = String(rounds.length - 1).padStart(2, "0");
    fields.status.textContent = round.status;
    fields.status.dataset.status = round.status;
    const score = metric(round, "recall_at_budget");
    const previousScore = index > 0 ? metric(rounds[index - 1], "recall_at_budget") : null;
    const delta = score === null || previousScore === null ? null : score - previousScore;
    const best = Math.max(...rounds.slice(0, index + 1)
      .map((item) => metric(item, "recall_at_budget") ?? Number.NEGATIVE_INFINITY));
    fields.score.textContent = formatScore(score);
    fields.delta.textContent = delta === null ? "—" : `${delta >= 0 ? "+" : ""}${delta.toFixed(3)}`;
    fields.best.textContent = Number.isFinite(best) ? best.toFixed(3) : "—";
    if (fields.baselineDelta) {
      const baselineDelta = score === null ? null : score - baseline;
      fields.baselineDelta.textContent = baselineDelta === null ? "AlphaApollo —"
        : `AlphaApollo ${baselineDelta >= 0 ? "+" : ""}${baselineDelta.toFixed(3)}`;
      fields.baselineDelta.dataset.direction = baselineDelta > 0 ? "up"
        : baselineDelta < 0 ? "down" : "flat";
    }
    fields.fdr.textContent = formatScore(metric(round, "recall_at_fdr"));
    fields.calls.textContent = String(round.cumulative.state_calls);
    fields.inspected.textContent = String(round.cumulative.unique_candidates_inspected);
    fields.artifacts.textContent = String(round.cumulative.artifacts);
    fields.strategy.textContent = round.strategy;
    fields.proposal.textContent = round.proposal;
    const selectedGene = round.genes[0] || "—";
    const selectedEffect = (round.proposal_effects ?? [])
      .find((item) => item.gene === selectedGene)?.effect;
    const hasEffect = Number.isFinite(selectedEffect);
    const direction = !hasEffect ? "none" : selectedEffect > 0 ? "up" : selectedEffect < 0 ? "down" : "flat";
    const strength = relativeStrength(selectedEffect);
    const level = !hasEffect ? "unknown" : strength < 0.34 ? "low" : strength < 0.67 ? "medium" : "high";
    const levelLabel = level === "unknown" ? "—" : level.toUpperCase();
    const presentationStrength = hasEffect ? 0.25 + 0.75 * strength : 0.12;
    fields.perturbGene.textContent = selectedGene;
    fields.perturbLevel.textContent = `RELATIVE EFFECT ${levelLabel}`;
    fields.effect.textContent = hasEffect
      ? `${selectedEffect >= 0 ? "+" : ""}${selectedEffect.toFixed(4)} predicted Δ`
      : "—";
    fields.direction.textContent = direction === "up" ? "pathway activity predicted to increase"
      : direction === "down" ? "pathway activity predicted to decrease"
      : direction === "flat" ? "no predicted pathway change"
      : "effect not retained in this recording";
    perturbPanel.dataset.level = level;
    perturbPanel.dataset.direction = direction;
    const locusWidth = 85 * presentationStrength;
    locusEffect.setAttribute("x", direction === "down" ? String(110 - locusWidth) : "110");
    locusEffect.setAttribute("width", hasEffect ? locusWidth.toFixed(1) : "0");
    locusEffect.dataset.direction = direction;
    renderLocus(round.gene_locus);
    cell.dataset.level = level;
    cell.dataset.direction = direction;
    cell.style.setProperty("--bio-response-strength", String(presentationStrength));
    cell.style.setProperty("--bio-response-speed", `${(3.1 - 1.8 * presentationStrength).toFixed(2)}s`);
    const profile = round.response_profile;
    const matrixValues = profile?.values?.flat() ?? [];
    const matrixScale = Number.isFinite(profile?.scale) && profile.scale > 0 ? profile.scale : 1;
    matrixCells.forEach((matrixCell, matrixIndex) => {
      const rawValue = matrixValues[matrixIndex];
      const normalized = Number.isFinite(rawValue)
        ? Math.max(-1, Math.min(1, rawValue / matrixScale)) : 0;
      const magnitude = Math.abs(normalized);
      const hue = normalized < 0 ? 32 : 166;
      matrixCell.style.background = Number.isFinite(rawValue)
        ? `hsl(${hue} 78% ${18 + magnitude * 46}%)` : "rgba(255,255,255,.025)";
      matrixCell.style.opacity = Number.isFinite(rawValue) ? String(0.32 + magnitude * 0.68) : "0.2";
      matrixCell.title = Number.isFinite(rawValue) ? rawValue.toFixed(5) : "unavailable";
    });
    cell.dataset.available = matrixValues.length ? "true" : "false";
    fields.cellActivity.textContent = matrixValues.length ? `${selectedGene} · RAW STATE OUTPUT`
      : "RAW MATRIX UNAVAILABLE";
    fields.matrixDirection.textContent = direction === "down" ? "NEGATIVE PATHWAY Δ"
      : direction === "up" ? "POSITIVE PATHWAY Δ" : "Δ VS CONTROL";
    fields.matrixDetail.textContent = matrixValues.length
      ? `${profile.values.length}/${profile.source_cell_count} CELLS · ${profile.feature_ids.length}/${profile.source_feature_count} FEATURES`
      : "No raw response projection retained for this run";
    pathway.dataset.direction = direction;
    pathway.style.setProperty("--bio-response-strength", String(0.2 + 0.8 * strength));
    pathway.style.setProperty("--bio-response-speed", `${(1.8 - 0.8 * strength).toFixed(2)}s`);
    effectBar.dataset.direction = direction;
    effectBar.style.width = `${strength * 50}%`;
    effectBar.style.left = direction === "down" ? `${50 - strength * 50}%` : "50%";
    fields.tool.textContent = round.tool
      ? `${round.tool} · ${round.queried} candidate genes` : "Seed baseline · no tool call";
    fields.evidence.textContent = round.effects.length
      ? round.effects.map((item) => `${item.gene} ${item.effect >= 0 ? "+" : ""}${item.effect.toFixed(4)}`).join(" · ")
      : "No tool evidence recorded for this step";
    fields.decision.textContent = `${round.status.toUpperCase()} · ${round.decision} · ${round.artifacts} new artifact(s)`;
    genes.forEach((node, geneIndex) => {
      node.textContent = round.genes[geneIndex] || "—";
    });
    timeline.forEach((button, buttonIndex) => {
      button.classList.toggle("active", buttonIndex === index);
      button.classList.toggle("visited", buttonIndex <= index);
    });
    slider.value = String(index);
    slider.max = String(rounds.length - 1);
    drawCurve();
    document.querySelectorAll(".bio-step").forEach((step) => step.classList.remove("synced"));
    document.querySelector(`#bio-step-${round.round}`)?.classList.add("synced");
    restartStepAnimation();
  }

  function setPlaying(playing) {
    if (timer !== null) window.clearInterval(timer);
    timer = null;
    play.textContent = playing ? "❚❚ PAUSE" : "▶ PLAY";
    play.classList.toggle("active", playing);
    if (playing) {
      timer = window.setInterval(() => show(index === rounds.length - 1 ? 0 : index + 1), 1800);
    }
  }

  timeline.forEach((button) => {
    button.addEventListener("click", () => {
      setPlaying(false);
      show(Number(button.dataset.bioFrame));
    });
  });
  root.querySelector("[data-bio-previous]").addEventListener("click", () => {
    setPlaying(false);
    show(index - 1);
  });
  root.querySelector("[data-bio-next]").addEventListener("click", () => {
    setPlaying(false);
    show(index + 1);
  });
  play.addEventListener("click", () => setPlaying(timer === null));
  slider.addEventListener("input", () => {
    setPlaying(false);
    show(Number(slider.value));
  });
  show(0);
})();
