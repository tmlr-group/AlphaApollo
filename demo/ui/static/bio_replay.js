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
  let index = 0;
  let timer = null;

  function show(next) {
    index = Math.max(0, Math.min(rounds.length - 1, next));
    const round = rounds[index];
    fields.round.textContent = round.round === 0 ? "SEED" : `ROUND ${round.round}`;
    fields.status.textContent = round.status;
    fields.status.dataset.status = round.status;
    fields.score.textContent = Number.isFinite(round.metrics.recall_at_budget)
      ? round.metrics.recall_at_budget.toFixed(3) : "—";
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
  show(0);
})();
