"use strict";

(() => {
  const root = document.querySelector("[data-bio-replay]");
  const source = document.querySelector("#bio-replay-data");
  if (!root || !source) return;
  const rounds = JSON.parse(source.textContent).rounds;
  if (!Array.isArray(rounds) || rounds.length === 0) return;

  const fields = Object.fromEntries(
    [...root.querySelectorAll("[data-bio-field]")].map((node) => [node.dataset.bioField, node]),
  );
  const genes = [...root.querySelectorAll("[data-bio-gene]")];
  const timeline = [...root.querySelectorAll("[data-bio-frame]")];
  const play = root.querySelector("[data-bio-play]");
  const stage = root.querySelector(".bio-replay-stage");
  const curve = root.querySelector("[data-bio-curve]");
  const slider = root.querySelector("[data-bio-slider]");
  let index = 0;
  let timer = null;

  function metric(round, name) {
    const value = round.metrics?.[name];
    return Number.isFinite(value) ? value : null;
  }

  function formatScore(value) {
    return value === null ? "—" : value.toFixed(3);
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
    curve.innerHTML = `${grid}${polyline(budget, "budget-line")}${polyline(fdr, "fdr-line")}${dots}${labels}`;
    curve.querySelectorAll("[data-bio-curve-frame]").forEach((node) => {
      node.addEventListener("click", () => show(Number(node.dataset.bioCurveFrame)));
    });
  }

  function show(next) {
    index = Math.max(0, Math.min(rounds.length - 1, next));
    const round = rounds[index];
    fields.round.textContent = round.round === 0 ? "SEED" : `ROUND ${round.round}`;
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
    fields.fdr.textContent = formatScore(metric(round, "recall_at_fdr"));
    fields.calls.textContent = String(round.cumulative.state_calls);
    fields.inspected.textContent = String(round.cumulative.unique_candidates_inspected);
    fields.artifacts.textContent = String(round.cumulative.artifacts);
    fields.strategy.textContent = round.strategy;
    fields.proposal.textContent = round.proposal;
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
    stage.classList.remove("animate-step");
    window.requestAnimationFrame(() => stage.classList.add("animate-step"));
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
  root.querySelector("[data-bio-previous]").addEventListener("click", () => show(index - 1));
  root.querySelector("[data-bio-next]").addEventListener("click", () => show(index + 1));
  play.addEventListener("click", () => setPlaying(timer === null));
  slider.addEventListener("input", () => {
    setPlaying(false);
    show(Number(slider.value));
  });
  show(0);
})();
