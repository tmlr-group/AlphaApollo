import { test, expect } from "@playwright/test";
import { mkdir, readFile, writeFile } from "node:fs/promises";
import { spawnSync } from "node:child_process";

test("empty or undersized timed acceptance plans fail before browser launch", async ({}, testInfo) => {
  const directory = testInfo.outputPath("plans");
  await mkdir(directory, { recursive: true });
  for (const [index, plan] of [
    { steps: [] },
    {
      steps: [{ scenario: "S1", profile_id: "read", prompt: "Synthetic" }],
      duration_s: 900,
    },
  ].entries()) {
    const file = `${directory}/plan-${index}.json`;
    await writeFile(file, JSON.stringify(plan));
    const result = spawnSync(
      process.execPath,
      [
        new URL("../live.mjs", import.meta.url).pathname,
        "http://127.0.0.1:49991",
        `${directory}/evidence-${index}`,
        "daily",
        file,
      ],
      { encoding: "utf8" },
    );
    expect(result.status).not.toBe(0);
    expect(result.stderr).toContain("Daily plan needs");
  }
});

test("approval denial preserves composer, focus, literal diff and visible receipt", async ({
  page,
  context,
}, testInfo) => {
  const state = await fixture(context);
  const task = {
    ...structuredClone(completed),
    id: "permissions",
    status: "running",
    events: [{ seq: 1, state: "running" }],
    operations: [
      {
        id: "a".repeat(64),
        state: "pending",
        proposal: {
          tool: "edit",
          arguments: { path: "settings.json" },
          diff: "-1\n+<img src=x>",
          revisions: { "settings.json": "hash" },
        },
      },
    ],
  };
  state.tasks.push(task);
  await page.goto("http://127.0.0.1:49991/#permissions");
  await expect(
    page.getByRole("button", { name: "↗ operations", exact: true }),
  ).toHaveCount(0);
  task.artifacts.push("operations");
  await expect(
    page.getByRole("button", { name: "↗ operations", exact: true }),
  ).toBeVisible();
  await page.getByLabel("Your input").fill("Preserve this draft");
  const deny = page.getByRole("button", { name: "Deny this action" });
  await deny.focus();
  await page.screenshot({
    path: testInfo.outputPath("fixture-permission.png"),
  });
  await deny.press("Enter");
  await expect(page.locator("#operations")).toContainText("denied");
  await expect(page.locator("#operations")).toContainText("<img src=x>");
  await expect(page.locator("#operations img")).toHaveCount(0);
  await expect(page.locator("#task-title")).toBeFocused();
  await expect(page.getByLabel("Your input")).toHaveValue(
    "Preserve this draft",
  );
  await page.screenshot({ path: testInfo.outputPath("fixture-denied.png") });
});

test("stop hides pending decisions and rejects delayed pre-stop snapshots", async ({
  page,
  context,
}) => {
  const state = await fixture(context);
  const task = {
    ...structuredClone(completed),
    id: "stop-race",
    status: "running",
    events: [{ seq: 1, state: "running" }],
    operations: [
      {
        id: "b".repeat(64),
        state: "pending",
        proposal: { tool: "edit", arguments: {}, revisions: {} },
      },
    ],
  };
  state.tasks.push(task);
  await page.goto("http://127.0.0.1:49991/#stop-race");
  await expect(
    page.getByRole("button", { name: "Allow this action" }),
  ).toBeVisible();
  await page.getByRole("button", { name: "Stop task", exact: true }).click();
  await expect(page.locator("#task-status")).toHaveText("stop_requested");
  await expect(
    page.getByRole("button", { name: "Allow this action" }),
  ).toHaveCount(0);
  await context.route("**/tasks/stop-race/events?after=0", async (route) => {
    await route.fulfill({
      json: {
        api_version: 1,
        task: {
          ...task,
          status: "running",
          events: [{ seq: 1, state: "running" }],
        },
      },
    });
  });
  await page.waitForTimeout(350);
  await expect(page.locator("#task-status")).toHaveText("stop_requested");
  await expect(page.locator("#stop-task")).toBeDisabled();
});

const root = new URL("../../alphaapollo/workbench/web/", import.meta.url);

test("a queued local hash change does not lose a rapid new task acknowledgement", async ({
  page,
  context,
}) => {
  await fixture(context);
  await page.goto("http://127.0.0.1:49991/#fixture-prior");
  await expect(page.locator("#task-id")).toHaveText("fixture-prior");
  await page.evaluate(() => {
    document.getElementById("new-task").click();
    document.getElementById("prompt").value = "Rapid new question";
    document.getElementById("task-form").requestSubmit();
  });
  await expect(page.locator("#task-id")).toHaveText("fixture-running");
});

test("skip navigation and history keyboard focus survive polling", async ({
  page,
  context,
}) => {
  await fixture(context);
  await page.goto("http://127.0.0.1:49991/#fixture-prior");
  await expect(page.locator("#task-id")).toHaveText("fixture-prior");
  await page.locator(".skip").focus();
  await page.keyboard.press("Enter");
  await expect(page.locator("#workspace")).toBeFocused();
  const history = page.locator("#history button").first();
  await history.focus();
  await page.waitForTimeout(1200);
  await expect(history).toBeFocused();
  await expect(page.locator("#connection")).toContainText("Connected");
  await history.press("Enter");
  await expect(page.locator("#task-id")).toHaveText("fixture-prior");
});

test("keyboard submit keeps multiline draft and a late acknowledgement cannot steal navigation", async ({
  page,
  context,
}) => {
  await fixture(context);
  let release, seen;
  const gate = new Promise((resolve) => {
    release = resolve;
  });
  const requested = new Promise((resolve) => {
    seen = resolve;
  });
  await context.route("**/api/v1/tasks", async (route) => {
    if (route.request().method() === "POST") {
      seen();
      await gate;
    }
    await route.fallback();
  });
  await page.goto("http://127.0.0.1:49991/");
  await page.locator("#prompt").fill("First line");
  await page.locator("#prompt").press("Enter");
  await page.locator("#prompt").press("Control+Enter");
  await requested;
  await page.locator("#new-task").click();
  await page.locator("#prompt").fill("New draft");
  release();
  await page.waitForTimeout(800);
  await expect(page.locator("#task-view")).toBeHidden();
  await expect(page.locator("#prompt")).toHaveValue("New draft");
});

test("artifact close prevents delayed content or focus theft", async ({
  page,
  context,
}) => {
  await fixture(context);
  let release, seen;
  const gate = new Promise((resolve) => {
    release = resolve;
  });
  const requested = new Promise((resolve) => {
    seen = resolve;
  });
  await context.route("**/artifacts/trajectory", async (route) => {
    seen();
    await gate;
    await route.fulfill({ contentType: "text/plain", body: "Late artifact" });
  });
  await page.goto("http://127.0.0.1:49991/#fixture-prior");
  const opener = page.getByRole("button", {
    name: "↗ trajectory",
    exact: true,
  });
  await opener.click();
  await requested;
  await page.locator("#close-artifact").click();
  await expect(opener).toBeFocused();
  await page.locator("#prompt").focus();
  release();
  await page.waitForTimeout(700);
  await expect(page.locator("#artifact-panel")).toBeHidden();
  await expect(page.locator("#prompt")).toBeFocused();
  await expect(page.locator("#artifact-content")).not.toContainText(
    "Late artifact",
  );
});

test("completed Markdown stays inert and stream reading position is preserved", async ({
  page,
  context,
}) => {
  const state = await fixture(context);
  state.tasks[0].evidence.outputs = [
    {
      text: "## Result\n**Verified** `code`\n```python\n<img src=x onerror=alert(1)>\n```",
    },
  ];
  await page.goto("http://127.0.0.1:49991/#fixture-prior");
  await expect(page.locator("#answer h4")).toHaveText("Result");
  await expect(page.locator("#answer strong")).toHaveText("Verified");
  await expect(page.locator("#answer pre code")).toContainText("<img");
  await expect(page.locator("#answer img")).toHaveCount(0);
  state.tasks[0].evidence.outputs = [
    { text: "`unfinished\n**unfinished\n```hello```" },
  ];
  state.tasks[0].events = [{ seq: 1, state: "completed" }];
  await expect(page.locator("#answer")).toHaveText(
    "`unfinished**unfinished```hello```",
  );
  await expect(page.locator("#answer pre")).toHaveCount(0);
  const task = state.tasks[0];
  task.status = "running";
  task.events = [{ seq: 2, state: "running" }];
  task.progress = {
    requests: Array.from({ length: 12 }, (_, i) => ({
      text: `Turn ${i}\n` + "Long public text\n".repeat(20),
      state: "receiving",
      tools: [],
    })),
  };
  await expect(page.locator(".stream-message")).toHaveCount(12);
  await page
    .locator(".stream-message")
    .first()
    .evaluate((e) => {
      const viewport = document.getElementById("output-scroll");
      viewport.scrollTop +=
        e.getBoundingClientRect().top - viewport.getBoundingClientRect().top;
    });
  await page.locator("#prompt").focus();
  const before = await page
    .locator(".stream-message")
    .first()
    .evaluate((e) => e.getBoundingClientRect().top);
  task.progress.requests.at(-1).text += "More output\n".repeat(20);
  await expect(page.locator(".stream-text").last()).toContainText(
    "More output",
  );
  // Browser scrollTop is integer-rounded while layout coordinates are fractional.
  expect(
    Math.abs(
      (await page
        .locator(".stream-message")
        .first()
        .evaluate((e) => e.getBoundingClientRect().top)) - before,
    ),
  ).toBeLessThan(1);
  await expect(page.locator("#prompt")).toBeFocused();
  await expect(page.locator("#jump-latest")).toBeVisible();
  await page.locator("#jump-latest").focus();
  await page.locator("#jump-latest").press("Enter");
  await expect(page.locator("#output-scroll")).toBeFocused();
  await expect(page.locator("#jump-latest")).toBeHidden();
  task.progress.requests.push({
    text: "Newest turn",
    state: "receiving",
    tools: [],
  });
  await expect(page.locator(".stream-message")).toHaveCount(13);
  expect(
    await page
      .locator("#output-scroll")
      .evaluate((e) => e.scrollHeight - e.scrollTop - e.clientHeight),
  ).toBeLessThan(40);
});

test("a live tool card opens the trajectory published after completion", async ({
  page,
  context,
}) => {
  const state = await fixture(context);
  const task = state.tasks[0];
  task.status = "running";
  task.artifacts = [];
  task.progress = {
    requests: [
      {
        text: "",
        state: "receiving",
        tools: [
          {
            call_id: "late-evidence",
            name: "read",
            arguments: "{}",
            status: "running",
          },
        ],
      },
    ],
  };
  await context.route("**/artifacts/trajectory", (route) =>
    route.fulfill({
      body: "Canonical late-evidence trajectory",
      contentType: "text/plain",
    }),
  );
  await context.route("**/artifacts/progress", (route) =>
    route.fulfill({ status: 404 }),
  );
  await page.goto("http://127.0.0.1:49991/#fixture-prior");
  await page.locator(".tool-card summary").click();
  await expect(
    page.getByRole("button", { name: "View execution evidence" }),
  ).toBeHidden();
  task.status = "completed";
  task.artifacts = ["trajectory"];
  task.events = [{ seq: 1, state: "completed" }];
  task.progress.requests[0].state = "completed";
  task.progress.requests[0].tools[0].status = "completed";
  await page.getByRole("button", { name: "View execution evidence" }).click();
  await expect(page.locator("#artifact-content")).toHaveText(
    "Canonical late-evidence trajectory",
  );
});

test("recovery remains explicit, preserves input, and blocks unsupported resume", async ({
  page,
  context,
}, testInfo) => {
  const state = await fixture(context);
  const parent = {
    ...structuredClone(completed),
    id: "interrupted",
    status: "interrupted",
    failure: { message: "Outcome unknown; saved read remains available." },
    recovery: {
      available: true,
      new_attempt: true,
      checkpoint_sha256: "a".repeat(64),
      reason: "One answer from saved read; no new tools.",
    },
  };
  state.tasks.push(parent);
  let resumes = 0;
  await context.route("**/tasks/interrupted/resume", async (route) => {
    resumes++;
    expect(route.request().postDataJSON().checkpoint_sha256).toBe(
      "a".repeat(64),
    );
    await route.fulfill({
      status: 409,
      json: { error: { message: "Workspace changed. Start a new attempt." } },
    });
  });
  await page.goto("http://127.0.0.1:49991/#interrupted");
  await expect(page.locator("#resume-task")).toBeVisible();
  await page.reload();
  await expect(page.locator("#resume-task")).toBeVisible();
  expect(resumes).toBe(0);
  await page.getByLabel("Your input").fill("Preserve new draft");
  await page.locator("#resume-task").focus();
  await page.locator("#resume-task").press("Enter");
  await expect(page.locator("#control-error")).toContainText(
    "Workspace changed",
  );
  await expect(page.getByLabel("Your input")).toHaveValue("Preserve new draft");
  parent.recovery = {
    available: false,
    new_attempt: false,
    reason: "Reconciliation required: uncertain write.",
  };
  await expect(page.locator("#resume-task")).toBeHidden();
  await expect(page.locator("#restart-task")).toBeHidden();
  await expect(page.locator("#recovery-note")).toContainText(
    "Reconciliation required",
  );
  await expect(page.locator("#task-notice")).toContainText("Outcome unknown");
  await page.screenshot({ path: testInfo.outputPath("fixture-recovery.png") });
});

test("delayed resume acknowledgement does not steal selection or composer focus", async ({
  page,
  context,
}) => {
  const state = await fixture(context);
  state.tasks.push({
    ...structuredClone(completed),
    id: "parent",
    status: "stopped",
    recovery: { available: true, checkpoint_sha256: "a".repeat(64) },
  });
  let release;
  const gate = new Promise((resolve) => (release = resolve));
  await context.route("**/tasks/parent/resume", async (route) => {
    await gate;
    await route.fulfill({
      json: {
        task: {
          ...structuredClone(completed),
          id: "child",
          ancestry: { kind: "resume", parent_id: "parent" },
        },
      },
    });
  });
  await page.goto("http://127.0.0.1:49991/#parent");
  await page.locator("#resume-task").click();
  await page.getByRole("button", { name: "＋ New task", exact: true }).click();
  await page.getByLabel("Your input").fill("Keep typing");
  release();
  await page.waitForTimeout(300);
  await expect(page.getByLabel("Your input")).toBeFocused();
  await expect(page.locator("#task-view")).toBeHidden();
});

test("approved test failure stays visible beside a false model success claim", async ({
  page,
  context,
}, testInfo) => {
  const state = await fixture(context);
  const task = {
    ...structuredClone(completed),
    id: "test-failure",
    status: "running",
    events: [{ seq: 1, state: "running" }],
    operations: [
      {
        id: "c".repeat(64),
        state: "pending",
        proposal: {
          tool: "run_tests",
          arguments: { command: "project_tests" },
          command: ["registered Python", "-I", "-B", "test_project.py"],
          revisions: {},
        },
      },
    ],
  };
  task.evidence.outputs[0].text = "All tests passed.";
  state.tasks.push(task);
  await page.goto("http://127.0.0.1:49991/#test-failure");
  const allow = page.getByRole("button", { name: "Allow this action" });
  await allow.focus();
  await allow.press("Enter");
  await expect(page.locator("#operations")).toContainText("run_tests · failed");
  await expect(page.locator("#operations")).toContainText(
    "Controlled test failure",
  );
  await expect(page.locator("#task-title")).toBeFocused();
  await expect(
    page.getByText("All tests passed.", { exact: true }).first(),
  ).toBeVisible();
  await page
    .locator("#operations")
    .evaluate((element) => element.scrollIntoView({ block: "start" }));
  await page.screenshot({
    path: testInfo.outputPath("fixture-failed-test.png"),
  });
});
const settings = {
  model: "fixture-model",
  sampling: { max_tokens: 128 },
  max_turns: 1,
  client: { max_concurrency: 1 },
};
const evidence = {
  outputs: [
    { text: '<img src=x onerror="window.unsafe=true"> 5', input: "2 + 3" },
  ],
  trajectory: [{ turn: 1, output: "5", finish_reason: "stop", tools: [] }],
  usage: null,
  identity: { model: "fixture", acceleration: null },
  settings,
  notices: [],
};
const completed = {
  id: "fixture-prior",
  project_id: "local",
  title: "Prior public fixture",
  status: "completed",
  events: [],
  evidence,
  artifacts: ["answer", "trajectory", "configuration", "provenance"],
};

async function fixture(context) {
  const tasks = [structuredClone(completed)];
  let submissions = 0,
    disconnected = false;
  await context.route("http://127.0.0.1:49991/**", async (route) => {
    const url = new URL(route.request().url());
    if (!url.pathname.startsWith("/api/")) {
      const name = url.pathname === "/" ? "index.html" : url.pathname.slice(1);
      if (!["index.html", "app.js", "style.css"].includes(name))
        return route.fulfill({ status: 404, body: "" });
      return route.fulfill({
        body: await readFile(new URL(name, root)),
        contentType: name.endsWith(".js")
          ? "text/javascript"
          : name.endsWith(".css")
            ? "text/css"
            : "text/html",
      });
    }
    if (disconnected) return route.abort();
    let body;
    if (url.pathname.endsWith("/bootstrap"))
      body = {
        projects: [{ id: "local", name: "Timing fixtures" }],
        profiles: [
          {
            id: "tiny",
            project_id: "local",
            name: "Controlled fixture",
            settings,
          },
        ],
      };
    else if (
      route.request().method() === "POST" &&
      url.pathname.endsWith("/stop")
    ) {
      const task = tasks.find((t) => t.id === url.pathname.split("/")[4]);
      task.status = "stop_requested";
      task.events.push({
        seq: (task.events.at(-1)?.seq || 0) + 1,
        state: "stop_requested",
      });
      body = { task };
    } else if (
      route.request().method() === "POST" &&
      url.pathname.endsWith("/approval")
    ) {
      const task = tasks.find((t) => t.id === url.pathname.split("/")[4]);
      const decision = route.request().postDataJSON();
      const operation = task.operations.find((o) => o.id === decision.id);
      operation.state = decision.decision === "allow" ? "failed" : "denied";
      operation.result = {
        exit_code: decision.decision === "allow" ? 1 : null,
        stderr: "Controlled test failure; no model claim overrides this.",
      };
      body = { task };
    } else if (route.request().method() === "POST") {
      submissions++;
      const request = route.request().postDataJSON();
      if (request.prompt === "reject")
        return route.fulfill({
          status: 409,
          json: {
            error: { message: "Controlled busy failure. Input preserved." },
          },
        });
      const task = {
        ...structuredClone(completed),
        id: "fixture-running",
        title: request.prompt,
        prompt: request.prompt,
        status: "running",
        evidence: { ...structuredClone(evidence), outputs: [], trajectory: [] },
        events: [
          { seq: 1, state: "accepted" },
          { seq: 2, state: "running" },
        ],
      };
      tasks.push(task);
      body = { task, created: true };
    } else if (url.pathname === "/api/v1/tasks") body = { tasks };
    else {
      const id = url.pathname.split("/")[4];
      const task = tasks.find((x) => x.id === id);
      if (url.pathname.includes("/artifacts/"))
        return route.fulfill({ json: task.evidence.outputs });
      body = {
        task,
        events: task.events,
        cursor: task.events.length,
        reset: false,
      };
    }
    return route.fulfill({ json: { api_version: 1, ...body } });
  });
  return {
    tasks,
    count: () => submissions,
    disconnect: (value) => {
      disconnected = value;
    },
  };
}

test("conversation drafts, pending input and selection survive refresh and delayed acknowledgement", async ({
  page,
  context,
}) => {
  const state = await fixture(context);
  const conversations = Object.fromEntries(
    ["a", "b"].map((id) => [
      id,
      {
        id,
        title: `Conversation ${id}`,
        project_id: "local",
        profile_id: "tiny",
        parent: null,
        inputs: [],
        tasks: [],
        workspace_notice: "Shared registered workspace; no snapshot.",
      },
    ]),
  );
  await context.route("**/bootstrap", (route) =>
    route.fulfill({
      json: {
        api_version: 1,
        capabilities: { conversations: true },
        projects: [{ id: "local", name: "Public fixtures" }],
        profiles: [
          { id: "tiny", project_id: "local", name: "Controlled", settings },
        ],
      },
    }),
  );
  let release, received;
  const arrived = new Promise((resolve) => {
    received = resolve;
  });
  const held = new Promise((resolve) => {
    release = resolve;
  });
  await context.route("**/conversations**", async (route) => {
    const parts = new URL(route.request().url()).pathname.split("/");
    if (parts.length === 4)
      return route.fulfill({
        json: {
          api_version: 1,
          conversations: Object.values(conversations),
          notices: [],
        },
      });
    const conversation = conversations[parts[4]];
    if (parts[5] === "input") {
      conversation.inputs.push({
        ...route.request().postDataJSON(),
        state: "queued",
      });
      received();
      await held;
    }
    if (parts[5] === "remove") conversation.inputs[0].state = "removed";
    return route.fulfill({ json: { api_version: 1, conversation } });
  });
  await page.goto("http://127.0.0.1:49991/");
  await page.locator("#conversation-select").selectOption("a");
  await expect(page.locator("#conversation-title")).toHaveText(
    "Conversation a",
  );
  await page.locator("#prompt").fill("A queued fact question");
  await page.locator("#submit").click();
  await arrived;
  await page.locator("#conversation-select").selectOption("b");
  await expect(page.locator("#conversation-title")).toHaveText(
    "Conversation b",
  );
  await page.locator("#prompt").fill("B unsent draft");
  release();
  await page.reload();
  await expect(page.locator("#conversation-title")).toHaveText(
    "Conversation b",
  );
  await expect(page.locator("#prompt")).toHaveValue("B unsent draft");
  await page.locator("#conversation-select").selectOption("a");
  await expect(page.locator("#conversation-pending")).toContainText("queued");
  await expect(page.locator("#prompt")).toHaveValue("A queued fact question");
  await page.locator("#input-mode").selectOption("steer");
  await expect
    .poll(() => page.locator("#input-mode").inputValue())
    .toBe("steer");
  const remove = page.getByRole("button", { name: "Remove pending input" });
  await remove.focus();
  conversations.a.tasks.push({
    ...structuredClone(completed),
    progress: { text: "Partial" },
  });
  await page.waitForTimeout(650);
  conversations.a.tasks[0].progress.text = "Another streamed token";
  await page.waitForTimeout(650);
  await expect(remove).toBeFocused();
  await remove.press("Enter");
  await expect(page.locator("#conversation-pending")).toContainText("removed");
  expect(state.count()).toBe(0);
});

test("context saves preserve newer edits and render memory as text without dispatch", async ({
  page,
  context,
}) => {
  const state = await fixture(context);
  const conversation = {
    id: "a",
    title: "Context fixture",
    project_id: "local",
    profile_id: "tiny",
    parent: null,
    tasks: [],
    inputs: [],
    workspace_notice: "Synthetic",
    context: {
      enabled: true,
      budget_tokens: 2048,
      constraints: "Initial",
      memory_ids: [],
    },
    project_notes: [
      {
        id: "f".repeat(64),
        entry: { content: "<img src=x onerror=window.unsafe=true>" },
      },
    ],
    context_report: null,
  };
  await context.route("**/bootstrap", (route) =>
    route.fulfill({
      json: {
        api_version: 1,
        capabilities: { conversations: true },
        projects: [{ id: "local", name: "Fixture" }],
        profiles: [
          { id: "tiny", project_id: "local", name: "Controlled", settings },
        ],
      },
    }),
  );
  let release, arrived;
  const waiting = new Promise((resolve) => {
    arrived = resolve;
  });
  const held = new Promise((resolve) => {
    release = resolve;
  });
  await context.route("**/conversations**", async (route) => {
    const parts = new URL(route.request().url()).pathname.split("/");
    if (parts.length === 4)
      return route.fulfill({
        json: { api_version: 1, conversations: [conversation], notices: [] },
      });
    if (parts[5] === "context") {
      conversation.context = route.request().postDataJSON();
      arrived();
      await held;
    }
    return route.fulfill({ json: { api_version: 1, conversation } });
  });
  await page.goto("http://127.0.0.1:49991/");
  await page.locator("#conversation-select").selectOption("a");
  await expect(page.locator("#conversation-title")).toHaveText(
    "Context fixture",
  );
  await page.locator("#context-panel > summary").click();
  await expect(page.locator("#project-notes")).toContainText("<img");
  await page.locator("#context-constraints").fill("Submitted constraints");
  await page.locator("#save-context").click();
  await waiting;
  await page.locator("#context-constraints").fill("Newer unsaved constraints");
  await page.locator("#context-constraints").focus();
  release();
  await expect(page.locator("#context-settings-note")).toContainText("Unsaved");
  await page.waitForTimeout(700);
  await expect(page.locator("#context-constraints")).toHaveValue(
    "Newer unsaved constraints",
  );
  await expect(page.locator("#context-constraints")).toBeFocused();
  expect(await page.evaluate(() => window.unsafe)).toBeUndefined();
  expect(state.count()).toBe(0);
  await page.locator("#memory-content").fill("Unsaved note draft");
  await page.reload();
  await expect(page.locator("#conversation-title")).toHaveText(
    "Context fixture",
  );
  await expect(page.locator("#memory-content")).toHaveValue(
    "Unsaved note draft",
  );
});

test("history, safe artifacts, missing usage, comparison and keyboard focus", async ({
  page,
  context,
}) => {
  const state = await fixture(context);
  state.tasks.push({
    ...structuredClone(completed),
    id: "other",
    title: "Second fixture",
  });
  await page.goto("http://127.0.0.1:49991/");
  await page.getByRole("button", { name: /Prior public fixture/ }).click();
  await expect(page.locator("#answer")).toContainText("<img");
  expect(await page.evaluate(() => window.unsafe)).toBeUndefined();
  await expect(page.locator("#usage")).toContainText("Unavailable");
  await page.getByRole("button", { name: "↗ trajectory", exact: true }).click();
  await expect(page.locator("#artifact-content")).toContainText("5");
  await page.getByRole("button", { name: "Compare", exact: true }).click();
  await expect(page.locator("#comparison")).toContainText("other");
  expect(state.count()).toBe(0);
  await page.getByRole("button", { name: "＋ New task", exact: true }).click();
  await expect(page.getByLabel("Your input")).toBeFocused();
});

test("a delayed old task response cannot reopen a cleared selection", async ({
  page,
  context,
}) => {
  await fixture(context);
  let release, seen;
  const gate = new Promise((resolve) => {
    release = resolve;
  });
  const requested = new Promise((resolve) => {
    seen = resolve;
  });
  await context.route("**/tasks/fixture-prior/events*", async (route) => {
    seen();
    await gate;
    await route.fallback();
  });
  await page.goto("http://127.0.0.1:49991/");
  await page.getByRole("button", { name: /Prior public fixture/ }).click();
  await requested;
  await page.getByRole("button", { name: "＋ New task", exact: true }).click();
  release();
  await expect(page.locator("#task-view")).toBeHidden();
  await page.waitForTimeout(1300);
  await expect(page.locator("#task-view")).toBeHidden();
});

test("a delayed comparison cannot attach another task's result after navigation", async ({
  page,
  context,
}) => {
  const state = await fixture(context);
  state.tasks.push({
    ...structuredClone(completed),
    id: "other",
    title: "Other task",
  });
  let release, seen;
  const gate = new Promise((resolve) => {
    release = resolve;
  });
  const requested = new Promise((resolve) => {
    seen = resolve;
  });
  await context.route("**/api/v1/tasks/other", async (route) => {
    seen();
    await gate;
    await route.fallback();
  });
  await page.goto("http://127.0.0.1:49991/#fixture-prior");
  await page.locator("#compare-button").click();
  await requested;
  await page.getByRole("button", { name: /Other task/ }).click();
  await expect(page.locator("#task-id")).toHaveText("other");
  release();
  await page.waitForTimeout(700);
  await expect(page.locator("#comparison")).toBeEmpty();
});

test("task deep links select the owning conversation without losing another draft", async ({
  page,
  context,
}) => {
  const state = await fixture(context);
  state.tasks[0].ancestry = { kind: "conversation", conversation_id: "a" };
  const conversations = ["a", "b"].map((id) => ({
    id,
    title: `Conversation ${id}`,
    project_id: "local",
    profile_id: "tiny",
    parent: null,
    inputs: [],
    tasks: id === "a" ? state.tasks : [],
    workspace_notice: "Shared workspace",
  }));
  await context.route("**/bootstrap", (route) =>
    route.fulfill({
      json: {
        api_version: 1,
        capabilities: { conversations: true },
        projects: [{ id: "local", name: "Fixture" }],
        profiles: [
          { id: "tiny", project_id: "local", name: "Fixture", settings },
        ],
      },
    }),
  );
  await context.route("**/conversations**", (route) => {
    const id = new URL(route.request().url()).pathname.split("/")[4];
    return route.fulfill({
      json: {
        api_version: 1,
        ...(id
          ? { conversation: conversations.find((item) => item.id === id) }
          : { conversations, notices: [] }),
      },
    });
  });
  await page.goto("http://127.0.0.1:49991/");
  await page.locator("#conversation-select").selectOption("b");
  await expect(page.locator("#conversation-title")).toHaveText(
    "Conversation b",
  );
  await page.locator("#prompt").fill("Private to B draft");
  await page.goto("http://127.0.0.1:49991/#fixture-prior");
  await expect(page.locator("#task-id")).toHaveText("fixture-prior");
  await expect(page.locator("#conversation-title")).toHaveText(
    "Conversation a",
  );
  await expect(page.locator("#prompt")).toHaveValue("");
  await page.locator("#conversation-select").selectOption("b");
  await expect(page.locator("#prompt")).toHaveValue("Private to B draft");
  expect(state.count()).toBe(0);
});

test("slow fixture survives reload, close, disconnect and ordered snapshot recovery", async ({
  page,
  context,
}) => {
  const state = await fixture(context);
  await page.goto("http://127.0.0.1:49991/");
  await page.getByLabel("Your input").fill("Slow synthetic task");
  await page.getByRole("button", { name: "Run task" }).click();
  await expect(page.locator("#task-status")).toHaveText("running");
  await page.reload();
  await expect(page.locator("#task-id")).toHaveText("fixture-running");
  await expect(page.locator("#timeline li")).toHaveCount(2);
  state.disconnect(true);
  await expect(page.locator("#connection")).toContainText("Connection lost");
  state.disconnect(false);
  await expect(page.locator("#connection")).toContainText("Connected");
  const url = page.url();
  await page.close();
  const running = state.tasks.at(-1);
  running.status = "completed";
  running.evidence = structuredClone(evidence);
  running.events.push({ seq: 3, state: "completed" });
  const reopened = await context.newPage();
  await reopened.goto(url);
  await expect(reopened.locator("#task-status")).toHaveText("completed");
  await expect(reopened.locator("#timeline li")).toHaveCount(3);
  expect(state.count()).toBe(1);
});

test("submission failure keeps input; narrow layout has no horizontal overflow", async ({
  page,
  context,
}) => {
  await fixture(context);
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto("http://127.0.0.1:49991/");
  await page.getByLabel("Your input").fill("reject");
  await page.getByRole("button", { name: "Run task" }).click();
  await expect(page.getByRole("alert")).toContainText(
    "Controlled busy failure",
  );
  await expect(page.getByLabel("Your input")).toHaveValue("reject");
  expect(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= window.innerWidth,
    ),
  ).toBe(true);
});

test("a registered PNG is displayed as an inert image", async ({
  page,
  context,
}) => {
  const state = await fixture(context);
  state.tasks[0].artifacts.push("plot");
  await context.route("**/artifacts/plot", (route) =>
    route.fulfill({
      contentType: "image/png",
      body: Buffer.from(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jHn8AAAAASUVORK5CYII=",
        "base64",
      ),
    }),
  );
  await page.goto("http://127.0.0.1:49991/#fixture-prior");
  await page.getByRole("button", { name: "↗ plot", exact: true }).click();
  await expect(page.getByAltText("Registered research plot")).toBeVisible();
  await expect
    .poll(() =>
      page.locator("#artifact-image").evaluate((image) => image.naturalWidth),
    )
    .toBe(1);
});

test("provider snapshots preserve partial cards, reconnect and unavailable evidence", async ({
  page,
  context,
}) => {
  const state = await fixture(context);
  await page.goto("http://127.0.0.1:49991/");
  await page.getByLabel("Your input").fill("Controlled tool sequence");
  await page.getByRole("button", { name: "Run task" }).click();
  const task = state.tasks.at(-1);
  task.progress = {
    version: 1,
    seq: 2,
    requests: [
      {
        request_id: "r:0",
        text: "Searching",
        state: "receiving",
        tools: [
          {
            call_id: "c",
            name: "read",
            arguments: '{"path":',
            status: "arguments incomplete",
            attempted: false,
            result: null,
          },
        ],
      },
    ],
  };
  await expect(page.locator(".tool-card")).toHaveCount(1);
  await page.locator(".tool-card summary").click();
  await expect(page.locator(".tool-card")).toContainText(
    "partial; never executed",
  );
  task.progress.seq++;
  const call = task.progress.requests[0].tools[0];
  Object.assign(call, {
    arguments: '{"path":"notes.txt"}',
    status: "completed",
    attempted: true,
    result: {
      stdout: '<img src=x onerror="window.unsafe=true"> FACT',
      exit_code: 0,
    },
  });
  task.progress.requests[0].state = "settled";
  await expect(page.locator(".tool-card")).toHaveAttribute("open", "");
  await expect(page.locator(".tool-card")).toContainText("FACT");
  expect(await page.evaluate(() => window.unsafe)).toBeUndefined();
  await page.reload();
  await expect(page.locator(".tool-card")).toHaveCount(1);
  expect(state.count()).toBe(1);
  state.disconnect(true);
  await expect(page.locator("#connection")).toContainText("Connection lost");
  state.disconnect(false);
  await expect(page.locator("#connection")).toContainText("Connected");
  await expect(page.locator(".tool-card")).toHaveCount(1);
  task.progress = {
    version: 1,
    seq: 0,
    requests: [],
    notice:
      "Live evidence is unavailable; inspect the preserved canonical run.",
  };
  await expect(page.locator(".tool-card")).toHaveCount(0);
  await expect(page.locator("#generation-note")).toContainText("unavailable");
  expect(state.count()).toBe(1);
});

test("failed run keeps partial output distinct from canonical completion", async ({
  page,
  context,
}) => {
  const state = await fixture(context);
  const task = state.tasks[0];
  task.status = "failed";
  task.evidence = { ...evidence, outputs: [], trajectory: [] };
  task.progress = {
    version: 1,
    seq: 2,
    requests: [
      { request_id: "r", text: "Partial only", state: "receiving", tools: [] },
    ],
  };
  await page.goto("http://127.0.0.1:49991/#fixture-prior");
  await expect(page.locator(".stream-message h4")).toContainText("incomplete");
  await expect(page.locator(".stream-text")).toHaveText("Partial only");
  await expect(page.locator("#answer")).not.toContainText("Partial only");
});
