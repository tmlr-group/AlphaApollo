// Explicit opt-in acceptance against an already running local workbench.
// Browser clicks submit real Apollo tasks; this is separate from fixture tests.
import { chromium, expect } from "@playwright/test";
import { mkdir, writeFile, readFile } from "node:fs/promises";
import { resolve, join, dirname } from "node:path";
import { createHash } from "node:crypto";

const [url, output, mode = "real", planFile] = process.argv.slice(2);
if (!url || !output || !/^http:\/\/127\.0\.0\.1:\d+$/.test(url))
  throw new Error(
    "Usage: node live.mjs http://127.0.0.1:PORT EVIDENCE_DIR [real|failure|recovery|wheel]",
  );
if (
  ![
    "real",
    "failure",
    "recovery",
    "wheel",
    "tools",
    "tools-wheel",
    "control",
    "control-wheel",
    "control-actions",
    "resume-pause",
    "resume-finish",
    "resume-retained",
    "conversations",
    "conversations-retained",
    "context",
    "daily",
  ].includes(mode)
)
  throw new Error("Unknown acceptance mode");
const destination = resolve(output);
await mkdir(destination); // Never overwrite earlier acceptance evidence.
const toolMode = mode.startsWith("tools");
const controlMode = mode.startsWith("control");
const resumeMode = mode.startsWith("resume-");
const conversationMode = mode.startsWith("conversations");
const plan =
  toolMode ||
  controlMode ||
  resumeMode ||
  conversationMode ||
  mode === "context" ||
  mode === "daily"
    ? JSON.parse(await readFile(planFile, "utf8"))
    : null;
async function fixtureSnapshot() {
  const root = join(dirname(resolve(planFile)), "workspace");
  const settings = await readFile(join(root, "settings.json"), "utf8");
  const test = await readFile(join(root, "test_project.py"));
  return {
    settings,
    test_sha256: createHash("sha256").update(test).digest("hex"),
  };
}
if (
  mode === "daily" &&
  (!Array.isArray(plan.steps) ||
    plan.steps.length === 0 ||
    plan.steps.length > 20 ||
    !Number.isFinite(plan.duration_s ?? 0) ||
    (plan.duration_s ?? 0) < 0 ||
    (plan.duration_s ?? 0) > 1200 ||
    ((plan.duration_s ?? 0) > 0 && plan.steps.length < 2) ||
    plan.steps.some(
      (step) =>
        !step ||
        [step.scenario, step.profile_id, step.prompt].some(
          (value) => typeof value !== "string" || !value.trim(),
        ) ||
        (step.decision && !["allow", "deny"].includes(step.decision)),
    ))
)
  throw new Error(
    "Daily plan needs 1–20 named steps with profile_id and prompt, allow/deny decisions, and 0–1200 seconds (at least two steps for timed sessions).",
  );
const browser = await chromium.launch({ channel: "chrome", headless: true });
const context = await browser.newContext({
  viewport: { width: 1440, height: 1000 },
  ...(plan?.storage_state ? { storageState: plan.storage_state } : {}),
});
context.setDefaultTimeout(15000);
// This legacy acceptance harness inspects advanced run evidence and deliberately
// starts independent runs for recovery/permission scenarios.
await context.addInitScript(() =>
  document.addEventListener("DOMContentLoaded", () => {
    document.getElementById("details-toggle").click();
    document.getElementById("activity-details").open = true;
    document.getElementById("chat-enabled").checked = false;
  }),
);
const watchdog = setTimeout(
  () => browser.close(),
  mode === "daily" ? ((plan.duration_s || 0) + 180) * 1000 : 180000,
);
let page = await context.newPage();
const errors = [];
const networkFailures = [],
  samples = [];
const resourceSamples = [];
const resourceSessions = [];
let resourceSampling = false;
let posts = 0;
function observe(tab) {
  // CDP counters describe this renderer, not physical unified-memory usage.
  context
    .newCDPSession(tab)
    .then(async (session) => {
      await session.send("Performance.enable");
      resourceSessions.push({ tab, session });
    })
    .catch((error) =>
      resourceSamples.push({ at: Date.now(), unavailable: String(error) }),
    );
  tab.on("pageerror", (error) => errors.push(error.message));
  tab.on("requestfailed", (request) =>
    networkFailures.push({ url: request.url(), error: request.failure() }),
  );
  tab.on("request", (request) => {
    if (request.method() === "POST" && request.url().endsWith("/api/v1/tasks"))
      posts++;
  });
  tab.on("response", async (response) => {
    if (!response.url().includes("/events?")) return;
    try {
      const { task } = await response.json();
      if (task?.progress)
        samples.push({
          at: Date.now(),
          id: task.id,
          status: task.status,
          ...task.progress,
        });
    } catch {
      /* A reload can discard an in-flight response body. */
    }
  });
}
observe(page);
context.on("page", observe);
const report = {
  mode,
  ui_url: url,
  tasks: [],
  console_errors: errors,
  network_failures: networkFailures,
  progress_samples: samples,
  renderer_resources: resourceSamples,
  scenarios: [],
  browser: browser.version(),
  started: new Date().toISOString(),
};

async function sampleResources() {
  if (resourceSampling) return;
  resourceSampling = true;
  try {
    for (const { tab, session } of resourceSessions) {
      if (tab.isClosed()) continue;
      try {
        const { metrics } = await session.send("Performance.getMetrics");
        resourceSamples.push({
          at: Date.now(),
          url: tab.url(),
          scope: "Chrome renderer CDP; heap bytes are not physical memory",
          metrics: Object.fromEntries(
            metrics
              .filter((m) =>
                [
                  "JSHeapUsedSize",
                  "JSHeapTotalSize",
                  "Nodes",
                  "Documents",
                  "JSEventListeners",
                ].includes(m.name),
              )
              .map((m) => [m.name, m.value]),
          ),
        });
      } catch (error) {
        resourceSamples.push({ at: Date.now(), unavailable: String(error) });
      }
    }
  } finally {
    resourceSampling = false;
  }
}
const resourceTimer = setInterval(sampleResources, 15000);

// The plan contains user questions and independent acceptance expectations.
// Tool requests still come only from the live model and the existing runtime.
async function dailyJourney() {
  const started = Date.now();
  const attempts = new Map();
  for (const [index, step] of plan.steps.entries()) {
    const count = (attempts.get(step.scenario) || 0) + 1;
    if (count > 3) throw new Error("At most three attempts per scenario");
    attempts.set(step.scenario, count);
    const scheduled =
      started +
      ((plan.duration_s || 0) * 1000 * index) /
        Math.max(1, plan.steps.length - 1);
    while (Date.now() < scheduled) {
      // Exercise navigation and persistence during an attended, finite session.
      await page.locator("#prompt").fill(`Unsent daily-use draft ${index}`);
      await page.reload();
      await expect(page.locator("#prompt")).toHaveValue(
        `Unsent daily-use draft ${index}`,
      );
      await expect(page.locator("#connection")).toContainText("Connected");
      await page.waitForTimeout(
        Math.min(10000, Math.max(0, scheduled - Date.now())),
      );
    }
    await page.locator("#new-task").click();
    await page.locator("#profile").selectOption(step.profile_id);
    await page.locator("#prompt").fill(step.prompt);
    const acknowledged = page.waitForResponse(
      (r) =>
        r.request().method() === "POST" && r.url().endsWith("/api/v1/tasks"),
    );
    await page.locator("#prompt").press("Control+Enter");
    const receipt = await (await acknowledged).json();
    if (!receipt.task) throw new Error(JSON.stringify(receipt));
    const id = receipt.task.id;
    const scenario = {
      name: step.scenario,
      attempt: count,
      id,
      prompt: step.prompt,
      started: Date.now(),
      decisions: [],
    };
    report.scenarios.push(scenario);
    await expect(page.locator("#task-id")).toHaveText(id);
    let reloaded = false,
      stopped = false;
    const deadline = Date.now() + 90000;
    while (Date.now() < deadline) {
      const status = await page.locator("#task-status").textContent();
      if (["completed", "failed", "stopped", "interrupted"].includes(status))
        break;
      const text = await page.locator("#live-activity").innerText();
      if (step.reload && !reloaded && text.includes("partial")) {
        scenario.before_reload = text;
        await page.screenshot({
          path: join(destination, `${index}-running.png`),
          fullPage: true,
        });
        await page.reload();
        await expect(page.locator("#task-id")).toHaveText(id);
        reloaded = true;
      }
      if (step.stop && !stopped && /partial/.test(text) && text.length > 80) {
        scenario.partial = text;
        await page.locator("#stop-task").focus();
        await page.locator("#stop-task").press("Enter");
        stopped = true;
      }
      const decision = page
        .getByRole("button", {
          name:
            step.decision === "deny" ? "Deny this action" : "Allow this action",
        })
        .first();
      if (
        step.decision &&
        (await decision.isVisible()) &&
        (await decision.isEnabled())
      ) {
        const operation = await decision
          .locator("..")
          .getAttribute("data-operation");
        if (!scenario.decisions.includes(operation)) {
          await page.screenshot({
            path: join(
              destination,
              `${index}-permission-${scenario.decisions.length}.png`,
            ),
            fullPage: true,
          });
          await decision.focus();
          await decision.press("Enter");
          scenario.decisions.push(operation);
        }
      }
      await page.waitForTimeout(80);
    }
    const task = await page.evaluate(
      async (taskId) =>
        (await (await fetch(`/api/v1/tasks/${taskId}`)).json()).task,
      id,
    );
    report.tasks.push(task);
    const answer = task.evidence.outputs.map((o) => o.text).join("\n");
    const calls = task.evidence.trajectory
      .flatMap((t) => t.tools)
      .filter((c) => c.attempted && c.status === "completed");
    scenario.status = task.status;
    scenario.answer = answer;
    scenario.reloaded = reloaded;
    scenario.passed =
      task.status === (step.stop ? "stopped" : "completed") &&
      (!step.expected || answer.includes(step.expected)) &&
      (!step.path || answer.includes(step.path)) &&
      (step.tools || []).every((name) => calls.some((c) => c.name === name)) &&
      (!step.decision ||
        task.operations.some(
          (o) =>
            o.state === (step.decision === "deny" ? "denied" : "completed"),
        )) &&
      (!step.reload || reloaded);
    scenario.finished = Date.now();
    for (const summary of await page.locator(".tool-card > summary").all()) {
      await summary.focus();
      await summary.press("Enter");
    }
    const evidenceButton = page
      .getByRole("button", { name: "View execution evidence", exact: true })
      .first();
    if (await evidenceButton.isVisible()) {
      const callId = await evidenceButton
        .locator("..")
        .getAttribute("data-call-id");
      await evidenceButton.focus();
      await evidenceButton.press("Enter");
      if (task.evidence.trajectory.length)
        await expect(page.locator("#artifact-content")).toContainText(callId);
      else await expect(page.locator("#artifact-content")).toHaveText("[]");
      await page.locator("#close-artifact").press("Enter");
    }
    await page
      .locator("#task-view .assistant-label")
      .evaluate((e) => e.scrollIntoView());
    await page.screenshot({
      path: join(destination, `${index}-desktop.png`),
      fullPage: false,
    });
    await page.setViewportSize({ width: 1024, height: 800 });
    await page.screenshot({
      path: join(destination, `${index}-laptop.png`),
      fullPage: false,
    });
    if (
      await page.evaluate(
        () => document.documentElement.scrollWidth > innerWidth,
      )
    )
      throw new Error("Laptop horizontal overflow");
    await page.setViewportSize({ width: 1440, height: 1000 });
    if (
      ["accepted", "running", "stop_requested", "stopping"].includes(
        task.status,
      )
    )
      throw new Error(
        "Task did not settle; stop dispatch and preserve evidence",
      );
    if (
      task.status === "completed" &&
      (await page.locator("#compare-button").isEnabled())
    ) {
      await page.locator("#compare-button").click();
      await expect(page.locator("#comparison")).toContainText("Record");
      await page.screenshot({
        path: join(destination, `${index}-comparison.png`),
        fullPage: true,
      });
    }
  }
  report.elapsed_s = (Date.now() - started) / 1000;
  report.passed = report.scenarios.every((s) => s.passed) && !errors.length;
  if (!report.passed)
    throw new Error(
      "Daily acceptance has failed scenarios; inspect the retained report.",
    );
}
async function ordinaryJourney() {
  await page.screenshot({
    path: join(destination, "history-desktop.png"),
    fullPage: true,
  });
  const scenarios = controlMode
    ? mode === "control-wheel"
      ? ["approve"]
      : mode === "control-actions"
        ? ["deny", "approve"]
        : ["stop", "deny", "approve"]
    : toolMode
      ? mode === "tools-wheel"
        ? ["calculation"]
        : Object.keys(plan)
      : [];
  const prompts = controlMode
    ? scenarios.map((name) =>
        name === "stop"
          ? "Write a long numbered list of 200 simple research ideas. Do not call any tools. Keep writing until the output limit."
          : plan.prompt,
      )
    : toolMode
      ? scenarios.map((name) => plan[name].prompt)
      : mode === "real"
        ? [
            "Count from 1 to 70 in order, separated by spaces.",
            "What is 17 + 25? Reply with only the number.",
            'Extract the color from: "The amber lamp is on." Reply with one word.',
          ]
        : [
            mode === "failure"
              ? "What is 3 + 4? Reply with only the number."
              : mode === "wheel"
                ? "What is 6 + 7? Reply with only the number."
                : "What is 8 + 9? Reply with only the number.",
          ];
  for (let index = 0; index < prompts.length; index++) {
    const fixtureBefore = controlMode ? await fixtureSnapshot() : null;
    await page.getByRole("button", { name: "New chat", exact: true }).click();
    if (controlMode && plan.stop_profile && scenarios[index] === "stop")
      await page
        .getByLabel("Model profile", { exact: true })
        .selectOption(plan.stop_profile);
    else if (controlMode && plan.edit_profile)
      await page
        .getByLabel("Model profile", { exact: true })
        .selectOption(plan.edit_profile);
    await page.getByLabel("Your input").fill(prompts[index]);
    const acknowledged = page.waitForResponse(
      (response) =>
        response.request().method() === "POST" &&
        response.url().endsWith("/api/v1/tasks"),
    );
    await page.getByRole("button", { name: "Send message" }).click();
    const acknowledgement = await (await acknowledged).json();
    if (!acknowledgement.task) throw new Error(JSON.stringify(acknowledgement));
    const id = acknowledgement.task.id;
    report.scenarios.push({
      name: scenarios[index] || String(index),
      id,
      prompt: prompts[index],
    });
    await expect(page.locator("#task-id")).toHaveText(id);
    if (controlMode) {
      const scenario = report.scenarios.at(-1);
      scenario.fixture_before = fixtureBefore;
      scenario.decisions = [];
      try {
        if (scenarios[index] === "stop") {
          await page.waitForFunction(
            () =>
              document.getElementById("task-status").textContent ===
                "running" &&
              [...document.querySelectorAll(".stream-text")].some(
                (e) =>
                  e.textContent.length > 5 &&
                  !e.textContent.startsWith("No assistant"),
              ),
          );
          scenario.partial_text = await page
            .locator("#live-activity")
            .innerText();
          await page.screenshot({
            path: join(destination, "before-stop.png"),
            fullPage: true,
          });
          await page
            .getByRole("button", { name: "Stop task", exact: true })
            .click();
          await expect(page.locator("#task-status")).toHaveText("stopped", {
            timeout: 70000,
          });
        } else {
          const deadline = Date.now() + 45000;
          while (Date.now() < deadline) {
            const status = await page.locator("#task-status").textContent();
            if (
              ["completed", "failed", "stopped", "interrupted"].includes(status)
            )
              break;
            const name =
              scenarios[index] === "deny"
                ? "Deny this action"
                : "Allow this action";
            const button = page.getByRole("button", { name }).first();
            if ((await button.isVisible()) && (await button.isEnabled())) {
              const operation = await button
                .locator("..")
                .getAttribute("data-operation");
              if (!scenario.decisions.some((d) => d.operation === operation)) {
                await page.screenshot({
                  path: join(
                    destination,
                    `${scenarios[index]}-proposal-${scenario.decisions.length}.png`,
                  ),
                  fullPage: true,
                });
                await button.focus();
                await button.press("Enter");
                scenario.decisions.push({
                  operation,
                  decision: name,
                  at: Date.now(),
                });
              }
            }
            await page.waitForTimeout(50);
          }
          await expect(page.locator("#task-status")).toHaveText("completed", {
            timeout: 1000,
          });
        }
      } catch (error) {
        scenario.failure = String(error);
      }
      const task = await page.evaluate(
        async (taskId) =>
          (await (await fetch(`/api/v1/tasks/${taskId}`)).json()).task,
        id,
      );
      report.tasks.push(task);
      scenario.fixture_after = await fixtureSnapshot();
      const operations = task.operations || [];
      const calls = task.evidence.trajectory.flatMap((turn) => turn.tools);
      const answer = task.evidence.outputs.map((o) => o.text).join("\n");
      scenario.passed =
        !scenario.failure &&
        scenario.fixture_before.test_sha256 ===
          scenario.fixture_after.test_sha256 &&
        (scenarios[index] === "stop"
          ? task.status === "stopped" &&
            task.failure.backend_outcome === "unknown"
          : scenarios[index] === "deny"
            ? operations.some((o) => o.state === "denied") &&
              scenario.fixture_before.settings ===
                scenario.fixture_after.settings &&
              !operations.some((o) =>
                ["started", "completed"].includes(o.state),
              ) &&
              /denied|denial|permission/i.test(answer)
            : operations.length === 2 &&
              JSON.parse(scenario.fixture_after.settings).multiplier ===
                plan.expected &&
              operations.every(
                (o) => o.state === "completed" && o.result.exit_code === 0,
              ) &&
              calls.some((c) => c.name === "read" && c.attempted) &&
              /pass|success/i.test(answer));
      await page.screenshot({
        path: join(destination, `${scenarios[index]}-desktop.png`),
        fullPage: true,
      });
      await page.setViewportSize({ width: 1024, height: 800 });
      await page.screenshot({
        path: join(destination, `${scenarios[index]}-laptop.png`),
        fullPage: true,
      });
      await page.setViewportSize({ width: 1440, height: 1000 });
      if (task.artifacts.includes("operations")) {
        await page
          .getByRole("button", { name: "↗ operations", exact: true })
          .click();
        await expect(page.locator("#artifact-content")).toContainText(
          "proposal",
        );
        await page.getByRole("button", { name: "Close artifact" }).click();
      }
      if (["running", "stop_requested", "stopping"].includes(task.status))
        break;
      continue;
    }
    if (mode === "real" && index === 0) {
      await expect(page.locator("#task-status")).toHaveText("running");
      await page.screenshot({
        path: join(destination, "running-desktop.png"),
        fullPage: true,
      });
      await page.reload();
      await expect(page.locator("#task-id")).toHaveText(id);
      const taskUrl = page.url();
      await page.close();
      page = await context.newPage();
      await page.goto(taskUrl);
      await expect(page.locator("#task-id")).toHaveText(id);
    }
    if (toolMode && scenarios[index] === "stream") {
      const first = await page.waitForFunction(() => {
        const text = [...document.querySelectorAll(".stream-text")].at(
          -1,
        )?.textContent;
        return document.getElementById("task-status").textContent ===
          "running" &&
          text &&
          !text.startsWith("No assistant") &&
          text.length > 5
          ? text
          : false;
      });
      const firstText = await first.jsonValue();
      await page.waitForFunction((length) => {
        const text = [...document.querySelectorAll(".stream-text")].at(
          -1,
        )?.textContent;
        return (
          document.getElementById("task-status").textContent === "running" &&
          text?.length > length
        );
      }, firstText.length);
      await page.screenshot({
        path: join(destination, "provider-partial.png"),
        fullPage: true,
      });
      report.reload_during_run = {
        id,
        text: await page.locator("#live-activity").innerText(),
        at: Date.now(),
      };
      await page.reload();
      await expect(page.locator("#task-id")).toHaveText(id);
    }
    await expect(page.locator("#task-status")).toHaveText(
      mode === "failure" ? "failed" : "completed",
      { timeout: 90000 },
    );
    const task = await page.evaluate(
      async (taskId) =>
        (await (await fetch(`/api/v1/tasks/${taskId}`)).json()).task,
      id,
    );
    report.tasks.push(task);
    if (toolMode) {
      const scenario = scenarios[index],
        expected = plan[scenario];
      const calls = task.evidence.trajectory.flatMap((turn) => turn.tools);
      const answer = task.evidence.outputs.map((o) => o.text).join("\n");
      const successful = (name) =>
        calls.filter(
          (c) => c.name === name && c.status === "completed" && c.attempted,
        );
      let passed;
      if (scenario === "fact")
        passed =
          successful("grep").length > 0 &&
          successful("read").some((c) =>
            c.result.stdout.includes(expected.expected),
          ) &&
          answer.includes(expected.expected) &&
          answer.includes(expected.file);
      else if (scenario === "missing")
        passed =
          calls.some(
            (c) =>
              c.error?.code === expected.expected_error &&
              !c.attempted &&
              c.result == null,
          ) && answer.length > 0;
      else
        passed =
          successful("calculate").some(
            (c) => c.result.stdout === expected.expected,
          ) && answer.includes(expected.expected);
      const ids = calls.map((c) => c.call_id);
      report.scenarios.at(-1).passed =
        Boolean(passed) && new Set(ids).size === ids.length;
      report.scenarios.at(-1).finish_reasons = task.evidence.trajectory.map(
        (t) => t.finish_reason,
      );
      for (const card of await page.locator(".tool-card").all())
        await card.locator("summary").click();
      await expect(page.locator(".tool-card")).toHaveCount(calls.length);
    }
    await page.screenshot({
      path: join(destination, `${mode}-${index}-desktop.png`),
      fullPage: true,
    });
  }
  if (toolMode) {
    const streaming = report.tasks.find(
      (t) => t.id === report.reload_during_run?.id,
    );
    if (streaming) {
      const live = samples.filter(
        (s) => s.id === streaming.id && s.status === "running",
      );
      const lengths = new Set(
        live.flatMap((s) =>
          s.requests.filter((r) => r.text).map((r) => r.text.length),
        ),
      );
      report.native_text_visible_before_completion = lengths.size >= 2;
      const requests = streaming.progress.requests;
      report.reconnect_exactly_once =
        new Set(requests.map((r) => r.request_id)).size === requests.length &&
        posts === prompts.length;
    }
  }
  if (mode !== "failure") {
    await page
      .getByRole("button", { name: "↗ trajectory", exact: true })
      .click();
    await expect(page.locator("#artifact-content")).not.toHaveText(
      "Loading artifact…",
    );
    await page.screenshot({
      path: join(destination, "artifact-desktop.png"),
      fullPage: true,
    });
    await page.getByRole("button", { name: "Close artifact" }).click();
    if (mode === "real") {
      await page.getByRole("button", { name: "Compare", exact: true }).click();
      await expect(page.locator("#comparison table")).toBeVisible();
      await page.screenshot({
        path: join(destination, "compare-desktop.png"),
        fullPage: true,
      });
    }
  }
  await page.setViewportSize({ width: 390, height: 844 });
  await page.evaluate(() => window.scrollTo(0, 0));
  await page.screenshot({
    path: join(destination, `${mode}-narrow.png`),
    fullPage: false,
  });
  await page
    .locator("#task-view .assistant-label")
    .evaluate((element) => element.scrollIntoView({ block: "start" }));
  await page.screenshot({
    path: join(destination, `${mode}-narrow-task.png`),
    fullPage: false,
  });
  if (
    await page.evaluate(
      () => document.documentElement.scrollWidth > window.innerWidth,
    )
  )
    throw new Error("Narrow viewport overflow");
  if (errors.length) throw new Error("Browser console errors");
  report.submission_posts = posts;
  report.passed = controlMode
    ? report.scenarios.length === scenarios.length &&
      report.scenarios.every((s) => s.passed)
    : !toolMode ||
      (report.scenarios.every((s) => s.passed) &&
        (mode === "tools-wheel" ||
          (report.native_text_visible_before_completion &&
            report.reconnect_exactly_once)));
  if (!report.passed)
    throw new Error(
      "One or more actual tool/streaming acceptance gates failed; evidence retained.",
    );
}

async function conversationJourney() {
  async function selectConversationWithKeyboard(id) {
    const select = page.locator("#conversation-select");
    const { prefix, matches } = await select.evaluate((element, value) => {
      const choices = [...element.options];
      const prefix = choices
        .find((option) => option.value === value)
        ?.textContent.trim()[0]
        .toLowerCase();
      return {
        prefix,
        matches: choices.filter((option) =>
          option.textContent.trim().toLowerCase().startsWith(prefix),
        ).length,
      };
    }, id);
    expect(prefix).toBeTruthy();
    expect(matches).toBe(1);
    await select.focus();
    // macOS headless Chrome does not open native select popups with arrows.
    // Unique fixture initials exercise real keyboard typeahead/change events.
    await select.press(prefix);
    await select.press("Tab");
    await expect(select).toHaveValue(id);
    report.scenarios.push(
      "Conversation selected with keyboard typeahead and Tab",
    );
  }
  const getConversation = async () =>
    page.evaluate(async () => {
      const id = localStorage.getItem("alpha-conversation");
      return (await (await fetch(`/api/v1/conversations/${id}`)).json())
        .conversation;
    });
  async function create(name, profile) {
    await page.locator("#new-task").click();
    await page.locator("#profile").selectOption(profile);
    await page.locator("#conversation-name").fill(name);
    await page.locator("#create-conversation").click();
    await expect(page.locator("#conversation-title")).toHaveText(name);
    return (await getConversation()).id;
  }
  async function send(prompt, expected, inputMode = "followup") {
    const before = (await getConversation()).tasks.length;
    await page.locator("#prompt").fill(prompt);
    await page.locator("#input-mode").selectOption(inputMode);
    await page.locator("#submit").click();
    await expect
      .poll(async () => (await getConversation()).tasks.length)
      .toBe(before + 1);
    const id = (await getConversation()).tasks.at(-1).id;
    await expect(page.locator("#task-id")).toHaveText(id);
    await expect(page.locator("#task-status")).toHaveText("completed", {
      timeout: 90000,
    });
    const task = (await getConversation()).tasks.at(-1);
    report.tasks.push(task);
    expect(task.evidence.outputs.map((o) => o.text).join("\n")).toContain(
      expected,
    );
    return task;
  }
  if (mode === "conversations-retained") {
    await expect(page.locator("#conversation-title")).toHaveText(
      "Separate fixture",
    );
    await expect(page.locator("#prompt")).toHaveValue(
      "Unsent draft retained across restart",
    );
    await expect(page.locator("#conversation-pending")).toContainText("queued");
    const before = await getConversation();
    await page.waitForTimeout(600);
    expect((await getConversation()).tasks.map((t) => t.id)).toEqual(
      before.tasks.map((t) => t.id),
    );
    expect(before.inputs.filter((i) => i.state === "queued")).toHaveLength(1);
    report.conversations = [before];
    report.scenarios.push(
      "Restart retained pending input and draft without dispatch",
    );
  } else {
    const parent = await create("Fixture conversation", plan.profile_id);
    const first = await send(plan.prompt, plan.expected);
    expect(
      first.evidence.trajectory
        .flatMap((t) => t.tools)
        .some((t) => t.tool_id === "read" || t.name === "read"),
    ).toBeTruthy();
    await page.locator("#conversation-name").fill("Alternative");
    await page.locator("#branch-boundary").selectOption(first.id);
    await page.locator("#branch-conversation").click();
    await expect(page.locator("#conversation-title")).toHaveText(
      "Alternative branch",
    );
    const child = (await getConversation()).id;
    const fork = await send(
      "Without using tools, write Branch: followed by the release token from the earlier read.",
      plan.expected,
      "answer",
    );
    await selectConversationWithKeyboard(parent);
    await expect(page.locator("#conversation-title")).toHaveText(
      "Fixture conversation",
    );
    expect((await getConversation()).tasks).toHaveLength(1);
    const follow = await send(
      "Without using tools, write Parent: followed by the release token from the earlier read.",
      plan.expected,
      "answer",
    );
    expect(fork.evidence.outputs[0].text).not.toEqual(
      follow.evidence.outputs[0].text,
    );
    const original = await getConversation();
    await selectConversationWithKeyboard(child);
    await expect(page.locator("#conversation-title")).toHaveText(
      "Alternative branch",
    );
    const branch = await getConversation();
    expect(branch.tasks.map((t) => t.id)).toEqual([first.id, fork.id]);
    await create("Separate fixture", plan.second_profile_id);
    const separate = await send(plan.prompt, plan.second_expected);
    expect(separate.evidence.outputs[0].text).not.toContain(plan.expected);
    await page.locator("#queue-only").check();
    await page
      .locator("#prompt")
      .fill("Repeat only the release token from this conversation.");
    await page.locator("#submit").click();
    await expect(
      page.getByRole("button", { name: "Send pending message", exact: true }),
    ).toBeEnabled();
    await page.locator("#prompt").fill("Unsent draft retained across restart");
    await page.reload();
    await expect(page.locator("#prompt")).toHaveValue(
      "Unsent draft retained across restart",
    );
    await expect(page.locator("#conversation-pending")).toContainText("queued");
    report.conversations = [original, branch, await getConversation()];
    report.scenarios.push(
      "Real read and exact-history follow-up",
      "Two isolated fixture conversations",
      "Committed branch with distinct continuations",
      "Refresh preserved draft and pending input",
    );
  }
  await context.storageState({ path: join(destination, "browser-state.json") });
  await page.screenshot({
    path: join(destination, "conversations-desktop.png"),
    fullPage: true,
  });
  await page.setViewportSize({ width: 1024, height: 768 });
  await page.screenshot({
    path: join(destination, "conversations-laptop.png"),
    fullPage: true,
  });
  expect(
    await page.evaluate(
      () => document.documentElement.scrollWidth > innerWidth,
    ),
  ).toBe(false);
  report.passed = !errors.length;
  if (!report.passed) throw new Error("Browser errors; evidence preserved");
}

async function contextJourney() {
  const get = () =>
    page.evaluate(async () => {
      const id = localStorage.getItem("alpha-conversation");
      return (await (await fetch(`/api/v1/conversations/${id}`)).json())
        .conversation;
    });
  async function create(name) {
    await page.locator("#new-task").click();
    await page.locator("#profile").selectOption(plan.profile_id);
    await page.locator("#conversation-name").fill(name);
    await page.locator("#create-conversation").click();
    await expect(page.locator("#conversation-title")).toHaveText(name);
    if ((await page.locator("#context-panel").getAttribute("open")) === null) {
      await page.locator("#context-panel > summary").click();
    }
    await configure(plan.context_budget ?? 2048);
  }
  async function configure(budget, constraints = "") {
    await page.locator("#context-enabled").check();
    await page.locator("#context-budget").fill(String(budget));
    await page.locator("#context-constraints").fill(constraints);
    await page.locator("#save-context").click();
    await expect
      .poll(async () => (await get()).context)
      .toMatchObject({ enabled: true, budget_tokens: budget, constraints });
    await expect(page.locator("#context-settings-note")).not.toContainText(
      "Unsaved",
    );
  }
  async function send(prompt, expected, inputMode = "answer") {
    const before = (await get()).tasks.length;
    await page.locator("#prompt").fill(prompt);
    await page.locator("#input-mode").selectOption(inputMode);
    await page.locator("#submit").click();
    await expect.poll(async () => (await get()).tasks.length).toBe(before + 1);
    const accepted = (await get()).tasks.at(-1).id;
    await expect(page.locator("#task-id")).toHaveText(accepted);
    await expect(page.locator("#task-status")).toHaveText(
      /completed|failed|interrupted/,
      { timeout: 90000 },
    );
    const data = await get();
    const task = data.tasks.at(-1);
    report.tasks.push(task);
    report.scenarios.push({
      prompt,
      context: data.context_report,
      status: task.status,
    });
    expect(task.status).toBe("completed");
    expect(task.evidence.outputs.map((o) => o.text).join("\n")).toContain(
      expected,
    );
    return data;
  }
  const constraints = "Reply in English. Cite file paths.";
  if (plan.search) {
    await create("Find and explain fixture");
    await send(
      "Use grep to search /workspace for Release token. Report the matching file path.",
      plan.search.path,
      "followup",
    );
    const answer = await send(
      "Read the matching note from the earlier search. Quote its exact release token and file path.",
      plan.search.expected,
      "followup",
    );
    const firstCalls = answer.tasks[0].evidence.trajectory.flatMap(
      (turn) => turn.tools,
    );
    const lastCalls = answer.tasks
      .at(-1)
      .evidence.trajectory.flatMap((turn) => turn.tools);
    expect(
      firstCalls.some(
        (call) =>
          call.name === "grep" &&
          call.attempted &&
          call.status === "completed" &&
          call.result?.stdout.includes(plan.search.path),
      ),
    ).toBe(true);
    expect(
      lastCalls.some((call) => {
        let arguments_;
        try {
          arguments_ = JSON.parse(call.arguments);
        } catch {
          return false;
        }
        return (
          call.name === "read" &&
          call.attempted &&
          call.status === "completed" &&
          call.result?.stdout.includes(plan.search.expected) &&
          [plan.search.path, `/workspace/${plan.search.path}`].includes(
            arguments_?.path,
          )
        );
      }),
    ).toBe(true);
    expect(
      answer.tasks
        .at(-1)
        .evidence.outputs.map((o) => o.text)
        .join("\n"),
    ).toContain(plan.search.path);
    await page
      .locator("#task-view .assistant-label")
      .evaluate((e) => e.scrollIntoView());
    await page.screenshot({ path: join(destination, "search-desktop.png") });
    report.passed = errors.length === 0;
    return;
  }
  if (plan.csv) {
    await create("CSV analysis fixture");
    await send(
      "Use read once on measurements.csv with offset 1. Quote its contents.",
      plan.csv.first_value,
      "followup",
    );
    if (plan.csv.extract_prompt)
      await send(plan.csv.extract_prompt, plan.csv.first_value);
    const answer = await send(
      plan.csv.prompt ||
        "Use calculate to add the two values in the earlier measurements.csv read. Report the sum and its file path.",
      plan.csv.sum,
      "followup",
    );
    const calls = answer.tasks.flatMap((task) =>
      task.evidence.trajectory.flatMap((turn) => turn.tools),
    );
    expect(
      calls.some(
        (call) =>
          call.name === "read" &&
          call.status === "completed" &&
          call.result?.stdout.includes(plan.csv.header || "sample,value"),
      ),
    ).toBe(true);
    expect(
      calls.some(
        (call) =>
          call.name === "calculate" &&
          call.status === "completed" &&
          typeof call.result?.stdout === "string" &&
          call.result.stdout.trim() !== "" &&
          Number.isFinite(Number(call.result?.stdout)) &&
          Number(call.result?.stdout) === Number(plan.csv.sum),
      ),
    ).toBe(true);
    expect(
      answer.tasks
        .at(-1)
        .evidence.outputs.map((o) => o.text)
        .join("\n"),
    ).toContain("measurements.csv");
    await page.screenshot({
      path: join(destination, "csv-desktop.png"),
      fullPage: true,
    });
    report.passed = errors.length === 0;
    return;
  }
  if (plan.source_conversation) {
    await page
      .locator("#conversation-select")
      .selectOption(plan.source_conversation);
    await expect(page.locator("#conversation-title")).toHaveText(
      plan.source_title || "Context research fixture",
    );
    await page.locator("#branch-boundary").selectOption(plan.source_task);
    await page.locator("#conversation-name").fill("Recovered context");
    await page.locator("#branch-conversation").click();
    await expect(page.locator("#conversation-title")).toHaveText(
      "Recovered context branch",
    );
    await page.locator("#context-panel > summary").click();
  } else {
    await create("Context research fixture");
    await send(plan.prompt, plan.expected, "followup");
  }
  await configure(2048, constraints);
  if (!plan.compaction_only)
    await send(
      "Without using tools, write Result: followed by the release token from the earlier read and its file path.",
      plan.expected,
    );
  await configure(plan.stress_budget, constraints);
  const compacted = await send(
    "Give the exact release token and source path shown in the extracted history. Do not use tools.",
    plan.expected,
  );
  expect(compacted.context_report.summary).toContain(plan.expected);
  expect(compacted.context_report.requests[0].compacted).toBe(true);
  expect(compacted.tasks.at(-1).evidence.outputs[0].text).toContain(
    "notes/aster.txt",
  );
  await page.screenshot({
    path: join(destination, "context-desktop.png"),
    fullPage: true,
  });
  await page.setViewportSize({ width: 1024, height: 800 });
  await page.locator("#context-panel").scrollIntoViewIfNeeded();
  await page.screenshot({
    path: join(destination, "context-laptop.png"),
    fullPage: false,
  });
  expect(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= innerWidth,
    ),
  ).toBe(true);
  await page.setViewportSize({ width: 1440, height: 1000 });
  if (plan.context_only) {
    report.passed = errors.length === 0;
    return;
  }
  await create("Approved memory fixture");
  await page.locator("#memory-content").fill(plan.memory);
  await page.locator("#save-memory").click();
  await expect(page.locator("#project-notes")).toContainText(plan.memory);
  await page.locator("#project-notes input").check();
  await page.locator("#save-context").click();
  await expect
    .poll(async () => (await get()).context.memory_ids.length)
    .toBe(1);
  const included = await send(
    "What is the approved project codename? Reply with the codename only. Do not use tools.",
    plan.codename,
    "followup",
  );
  expect(included.context_report.memory).toHaveLength(1);
  await page.locator("#project-notes input").uncheck();
  await page.locator("#save-context").click();
  await expect
    .poll(async () => (await get()).context.memory_ids.length)
    .toBe(0);
  const excluded = await send("Reply READY only.", "READY");
  expect(excluded.context_report.memory).toHaveLength(0);
  await page
    .getByRole("button", { name: "Remove project note", exact: true })
    .click();
  await expect(page.locator("#project-notes input")).toHaveCount(0);
  await create("After removal fixture");
  const removed = await send(
    "Reply READY only. Do not use tools.",
    "READY",
    "followup",
  );
  expect(removed.context_report.memory).toHaveLength(0);
  await page.screenshot({
    path: join(destination, "memory-removed-desktop.png"),
    fullPage: true,
  });
  report.passed = errors.length === 0;
  if (!report.passed) throw new Error("Context journey console errors");
}

try {
  await page.goto(url);
  await expect(page.locator("#connection")).toContainText("Connected");
  await sampleResources();
  if (conversationMode) await conversationJourney();
  else if (resumeMode) {
    if (mode === "resume-pause") {
      await page.locator("#profile").selectOption(plan.profile_id);
      await page.getByLabel("Your input").fill(plan.prompt);
      await page.locator("#submit").click();
      await expect(page.locator("#task-status")).toHaveText("running");
      const id = await page.locator("#task-id").textContent();
      await page.locator("#pause-read").click();
      report.before_reconnect = await page.evaluate(
        async (id) => (await (await fetch(`/api/v1/tasks/${id}`)).json()).task,
        id,
      );
      await page.reload();
      await expect(page.locator("#task-id")).toHaveText(id);
      await expect(page.locator("#task-status")).toHaveText("stopped", {
        timeout: 90000,
      });
      await expect(page.locator("#resume-task")).toBeVisible();
      report.reconnected_while_running =
        report.before_reconnect.status === "running";
    } else {
      await page.goto(`${url}/#${plan.parent_id}`);
      if (mode === "resume-finish") {
        await expect(page.locator("#resume-task")).toBeVisible();
        await page
          .getByLabel("Your input")
          .fill("Preserved draft during continuation");
        await page.locator("#resume-task").focus();
        await page.locator("#resume-task").press("Enter");
        await expect(page.locator("#task-status")).toHaveText("completed", {
          timeout: 90000,
        });
        await expect(page.locator("#attempt-ancestry")).toContainText(
          plan.parent_id,
        );
        await expect(page.getByLabel("Your input")).toHaveValue(
          "Preserved draft during continuation",
        );
      } else await expect(page.locator("#task-status")).toHaveText("completed");
      await expect(page.locator("#answer")).toContainText(plan.expected);
    }
    const id = await page.locator("#task-id").textContent();
    const task = await page.evaluate(
      async (id) => (await (await fetch(`/api/v1/tasks/${id}`)).json()).task,
      id,
    );
    report.tasks.push(task);
    await page.screenshot({
      path: join(destination, "recovery-desktop.png"),
      fullPage: true,
    });
    if (mode === "resume-pause") {
      await page
        .getByRole("button", { name: "↗ read-boundary", exact: true })
        .click();
      await expect(page.locator("#artifact-content")).toContainText(
        plan.expected,
      );
    } else {
      await page
        .getByRole("button", { name: "↗ trajectory", exact: true })
        .click();
      await expect(page.locator("#artifact-content")).toContainText(
        plan.expected,
      );
    }
    await page.screenshot({
      path: join(destination, "recovery-evidence.png"),
      fullPage: true,
    });
    await page.setViewportSize({ width: 1024, height: 768 });
    await page
      .locator("#task-view .assistant-label")
      .evaluate((e) => e.scrollIntoView());
    await page.screenshot({
      path: join(destination, "recovery-laptop.png"),
      fullPage: true,
    });
    if (
      await page.evaluate(
        () => document.documentElement.scrollWidth > innerWidth,
      )
    )
      throw new Error("Laptop viewport overflow");
    report.passed =
      !errors.length &&
      (mode !== "resume-pause" || report.reconnected_while_running) &&
      (mode !== "resume-finish" ||
        (task.evidence.trajectory.length === 1 &&
          !task.evidence.trajectory[0].tools.length));
    if (!report.passed)
      throw new Error("Recovery journey failed; evidence retained");
  } else if (mode === "context") await contextJourney();
  else if (mode === "daily") await dailyJourney();
  else await ordinaryJourney();
} catch (error) {
  report.failure = String(error);
  throw error;
} finally {
  clearTimeout(watchdog);
  clearInterval(resourceTimer);
  await sampleResources();
  report.finished = new Date().toISOString();
  await writeFile(
    join(destination, "browser-report.json"),
    JSON.stringify(report, null, 2),
  );
  await browser.close();
}
console.log(
  JSON.stringify({
    mode,
    passed: report.passed,
    task_ids: report.tasks.map((t) => t.id),
    answers: report.tasks.map((t) => t.evidence.outputs.map((o) => o.text)),
  }),
);
