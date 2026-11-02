// Explicit opt-in acceptance against an already running local workbench.
// Browser clicks submit real Apollo tasks; this is separate from fixture tests.
import { chromium, expect } from "@playwright/test";
import { mkdir, writeFile } from "node:fs/promises";
import { resolve, join } from "node:path";

const [url, output, mode = "real"] = process.argv.slice(2);
if (!url || !output || !/^http:\/\/127\.0\.0\.1:\d+$/.test(url))
  throw new Error(
    "Usage: node live.mjs http://127.0.0.1:PORT EVIDENCE_DIR [real|failure|recovery|wheel]",
  );
if (!["real", "failure", "recovery", "wheel"].includes(mode))
  throw new Error("Unknown acceptance mode");
const destination = resolve(output);
await mkdir(destination, { recursive: true });
const browser = await chromium.launch({ channel: "chrome", headless: true });
const context = await browser.newContext({
  viewport: { width: 1440, height: 1000 },
});
context.setDefaultTimeout(15000);
const watchdog = setTimeout(() => browser.close(), 180000);
let page = await context.newPage();
const errors = [];
page.on("pageerror", (error) => errors.push(error.message));
const report = {
  mode,
  ui_url: url,
  tasks: [],
  console_errors: errors,
  browser: browser.version(),
  started: new Date().toISOString(),
};
try {
  await page.goto(url);
  await expect(page.locator("#connection")).toContainText("Connected");
  await page.screenshot({
    path: join(destination, "history-desktop.png"),
    fullPage: true,
  });
  const prompts =
    mode === "real"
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
    await page
      .getByRole("button", { name: "＋ New task", exact: true })
      .click();
    await page.getByLabel("Your input").fill(prompts[index]);
    const acknowledged = page.waitForResponse(
      (response) =>
        response.request().method() === "POST" &&
        response.url().endsWith("/api/v1/tasks"),
    );
    await page.getByRole("button", { name: "Run task" }).click();
    const acknowledgement = await (await acknowledged).json();
    if (!acknowledgement.task) throw new Error(JSON.stringify(acknowledgement));
    const id = acknowledgement.task.id;
    await expect(page.locator("#task-id")).toHaveText(id);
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
    await page.screenshot({
      path: join(destination, `${mode}-${index}-desktop.png`),
      fullPage: true,
    });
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
    .locator(".task-heading")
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
  report.passed = true;
} finally {
  clearTimeout(watchdog);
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
