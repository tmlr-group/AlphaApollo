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

async function modelFixture(context, chatOptions) {
  const chat = chatOptions ? await chatFixture(context, chatOptions) : null;
  const state = chat?.state || (await fixture(context, false));
  const controls = {
    fail: false,
    reject: false,
    getWait: null,
    getStarted: false,
    actionWait: null,
    posts: [],
    loadFailure: null,
  };
  const models = [
    {
      id: "large",
      name: "Qwen3 4B",
      model: "qwen3-4b",
      quantization: "Q4_K_M",
      context_tokens: 4096,
      state: "loaded",
      owned: true,
      settings: { cache_mib: 512, idle_seconds: 300 },
      confirmed: { context_tokens: 4096, parallel: 1 },
    },
    {
      id: "small",
      name: "Qwen2.5 0.5B",
      model: "qwen2.5-0.5b",
      quantization: "Q4_K_M",
      context_tokens: 2048,
      state: "unloaded",
      owned: false,
      settings: { cache_mib: 128, idle_seconds: 60 },
      confirmed: null,
    },
  ];
  await context.route("**/bootstrap", (route) =>
    route.fulfill({
      json: {
        api_version: 1,
        capabilities: { model_management: true, conversations: Boolean(chat) },
        projects: [{ id: "local", name: "Public fixtures" }],
        profiles: [
          {
            id: "tiny",
            project_id: "local",
            name: "Public local profile",
            model_id: "large",
            conversation_supported: Boolean(chat),
            settings,
          },
        ],
      },
    }),
  );
  await context.route("**/api/v1/models**", async (route) => {
    const path = new URL(route.request().url()).pathname.split("/");
    if (route.request().method() === "POST") {
      const id = path[4],
        action = path[5],
        body = route.request().postDataJSON();
      controls.posts.push({ id, action, body });
      if (controls.actionWait) await controls.actionWait;
      if (controls.reject)
        return route.fulfill({
          status: 409,
          json: { error: { message: "Wait for owned task cleanup." } },
        });
      const model = models.find((m) => m.id === id);
      if (action === "settings") model.settings = body;
      else {
        model.state =
          action === "load" && !controls.loadFailure ? "loaded" : "unloaded";
        model.owned = model.state === "loaded";
        model.error = controls.loadFailure;
      }
      return route.fulfill({ json: { api_version: 1, model } });
    }
    if (controls.fail)
      return route.fulfill({
        status: 503,
        json: { error: { message: "Controlled status failure" } },
      });
    const result = {
      api_version: 1,
      models: structuredClone(models),
      busy: false,
      storage: {
        path: "~/Library/Application Support/AlphaApollo/tasks",
        persistence: "persistent",
        scope:
          "Local files only; no automatic Git publication or cloud upload.",
      },
    };
    if (controls.getWait) {
      controls.getStarted = true;
      await controls.getWait;
    }
    return route.fulfill({ json: result });
  });
  const attempts = [];
  await context.route(
    /\/api\/v1\/(tasks$|conversations\/[^/]+\/apply$)/,
    async (route) => {
      if (route.request().method() !== "POST") return route.fallback();
      const body = route.request().postDataJSON();
      attempts.push(body);
      if (chat?.controls.busy) return route.fallback();
      const alreadyApplied =
        chat &&
        [...chat.chats.values()].some((c) =>
          c.inputs.some((i) => i.id === body.id && i.state === "applied"),
        );
      if (!alreadyApplied && !["loaded", "sleeping"].includes(models[0].state))
        return route.fulfill({
          status: 409,
          json: {
            error: { code: "model_not_ready", message: "Model is not ready." },
          },
        });
      return route.fallback();
    },
  );
  return { state, models, controls, chat, attempts };
}

test("sending loads an unloaded model once and retries the identical request", async ({
  page,
  context,
}) => {
  const { models, controls, attempts } = await modelFixture(context);
  models[0].state = "unloaded";
  let release;
  controls.actionWait = new Promise((resolve) => {
    release = resolve;
  });
  await page.goto("http://127.0.0.1:49991/");
  await page.getByLabel("Your input").fill("Load then answer");
  await page.getByRole("button", { name: "Send message", exact: true }).click();
  await expect(page.locator("#composer-model-status")).toContainText(
    "Loading before sending",
  );
  await page.getByLabel("Your input").press("Enter");
  expect(attempts).toHaveLength(1);
  release();
  await expect.poll(() => attempts.length).toBe(2);
  expect(attempts[1]).toEqual(attempts[0]);
  expect(controls.posts.map((p) => p.action)).toEqual(["load"]);
  await expect(page.getByLabel("Your input")).toHaveValue("");
});

test("new chat and follow-up both reload after explicit unload", async ({
  page,
  context,
}) => {
  const { models, controls, attempts, chat } = await modelFixture(context, {});
  models[0].state = "unloaded";
  await page.goto("http://127.0.0.1:49991/");
  for (const prompt of ["First automatic load", "Continue after unload"]) {
    models[0].state = "unloaded";
    await page.getByLabel("Your input").fill(prompt);
    await page
      .getByRole("button", { name: "Send message", exact: true })
      .click();
    await expect(page.getByLabel("Your input")).toHaveValue("");
  }
  expect(chat.chats.size).toBe(1);
  expect([...chat.chats.values()][0].tasks).toHaveLength(2);
  expect(controls.posts.map((p) => p.action)).toEqual(["load", "load"]);
  expect(attempts[1]).toEqual(attempts[0]);
  expect(attempts[3]).toEqual(attempts[2]);
});

test("busy admission never starts an unloaded model", async ({
  page,
  context,
}) => {
  const { models, controls } = await modelFixture(context, { busy: true });
  models[0].state = "unloaded";
  await page.goto("http://127.0.0.1:49991/");
  await page.getByLabel("Your input").fill("Wait for the active task");
  await page.getByRole("button", { name: "Send message", exact: true }).click();
  await expect(page.locator("#submission-error")).toContainText("Worker busy");
  expect(controls.posts).toHaveLength(0);
});

test("held chat input stays unloaded and sending pending input loads it", async ({
  page,
  context,
}) => {
  const { models, controls, attempts } = await modelFixture(context, {});
  await page.goto("http://127.0.0.1:49991/");
  await page.getByLabel("Your input").fill("First answer");
  await page.getByRole("button", { name: "Send message", exact: true }).click();
  await expect(page.getByLabel("Your input")).toHaveValue("");
  models[0].state = "unloaded";
  await page.getByRole("button", { name: "Chat details", exact: true }).click();
  await page.locator("#queue-only").check();
  await page.getByLabel("Your input").fill("Held answer");
  await page
    .getByRole("button", { name: "Save pending message", exact: true })
    .click();
  await expect(page.getByLabel("Your input")).toHaveValue("");
  expect(controls.posts).toHaveLength(0);
  await page
    .getByRole("button", { name: "Send pending message", exact: true })
    .click();
  await expect.poll(() => attempts.length).toBe(3);
  expect(attempts[2]).toEqual(attempts[1]);
  expect(controls.posts.map((p) => p.action)).toEqual(["load"]);
});

test("load failure preserves the draft without looping or dispatching", async ({
  page,
  context,
}) => {
  const { models, controls, attempts } = await modelFixture(context);
  models[0].state = "unloaded";
  controls.loadFailure =
    "Model checksum differs from its profile; loading refused.";
  await page.goto("http://127.0.0.1:49991/");
  await page.getByLabel("Your input").fill("Retain on failure");
  await page.getByRole("button", { name: "Send message", exact: true }).click();
  await expect(page.locator("#submission-error")).toContainText("checksum");
  await expect(page.getByLabel("Your input")).toHaveValue("Retain on failure");
  expect(attempts).toHaveLength(1);
  expect(controls.posts).toHaveLength(1);
});

for (const change of ["draft", "navigation", "timeout"]) {
  test(`loading cancels dispatch on ${change} without repeating a load`, async ({
    page,
    context,
  }) => {
    const { models, controls, attempts } = await modelFixture(context);
    models[0].state = "loading";
    if (change === "timeout") await page.clock.install();
    await page.goto("http://127.0.0.1:49991/");
    await page.getByLabel("Your input").fill("Retain pending send");
    await page
      .getByRole("button", { name: "Send message", exact: true })
      .click();
    await expect(page.locator("#composer-model-status")).toContainText(
      "Loading before sending",
    );
    if (change === "draft")
      await page.getByLabel("Your input").fill("Edited draft");
    if (change === "navigation")
      await page.getByRole("button", { name: "New chat", exact: true }).click();
    if (change === "timeout") await page.clock.fastForward(120001);
    await expect(
      page.getByRole("button", { name: "Send message", exact: true }),
    ).toBeEnabled();
    expect(attempts).toHaveLength(1);
    expect(controls.posts).toHaveLength(0);
    if (change === "timeout") {
      await expect(page.locator("#submission-error")).toContainText(
        "may still be loading",
      );
      await expect(page.getByLabel("Your input")).toHaveValue(
        "Retain pending send",
      );
    }
  });
}

test("lost Apply acknowledgement reconciles without loading an unloaded model", async ({
  page,
  context,
}) => {
  const { models, controls, chat } = await modelFixture(context, {
    lose: "apply",
  });
  await page.goto("http://127.0.0.1:49991/");
  await page.getByLabel("Your input").fill("One answer only");
  await page.getByRole("button", { name: "Send message", exact: true }).click();
  await expect(page.locator("#submission-error")).toBeVisible();
  models[0].state = "unloaded";
  await page.getByRole("button", { name: "Send message", exact: true }).click();
  await expect(page.getByLabel("Your input")).toHaveValue("");
  expect([...chat.chats.values()][0].tasks).toHaveLength(1);
  expect(controls.posts).toHaveLength(0);
});

test("sleeping models dispatch without explicit load and external services remain untouched", async ({
  page,
  context,
}) => {
  const { models, controls, attempts } = await modelFixture(context);
  models[0].state = "sleeping";
  await page.goto("http://127.0.0.1:49991/");
  await page.getByLabel("Your input").fill("Wake with inference");
  await page.getByRole("button", { name: "Send message", exact: true }).click();
  await expect(page.getByLabel("Your input")).toHaveValue("");
  expect(attempts).toHaveLength(1);
  expect(controls.posts).toHaveLength(0);
  models[0].state = "external";
  await page.getByLabel("Your input").fill("Preserve external service");
  await page.getByRole("button", { name: "Send message", exact: true }).click();
  await expect(page.locator("#submission-error")).toContainText(
    "not available for automatic loading",
  );
  expect(controls.posts).toHaveLength(0);
});

test("model controls preserve drafts and target only the selected registered model", async ({
  page,
  context,
}) => {
  const { models, controls } = await modelFixture(context);
  await page.goto("http://127.0.0.1:49991/");
  await page.getByLabel("Your input").fill("Keep this message");
  await page.locator("#models-toggle").click();
  await expect(page.locator("#model-status")).toHaveText("Loaded");
  await expect(page.locator("#storage-location")).toContainText(
    "Persistent local directory",
  );
  await page.getByLabel("Prompt cache limit (MiB)").fill("256");
  models[0].state = "sleeping";
  await expect(page.locator("#model-status")).toHaveText("Sleeping");
  await expect(page.getByLabel("Prompt cache limit (MiB)")).toHaveValue("256");
  await expect(page.getByLabel("Prompt cache limit (MiB)")).toBeFocused();
  await page.locator("#managed-model").selectOption("small");
  await expect(page.getByLabel("Prompt cache limit (MiB)")).toHaveValue("128");
  await page.locator("#model-load").click();
  await expect(page.locator("#model-status")).toHaveText("Loaded");
  expect(controls.posts).toEqual([{ id: "small", action: "load", body: {} }]);
  await page.locator("#managed-model").selectOption("large");
  await expect(page.getByLabel("Prompt cache limit (MiB)")).toHaveValue("256");
  await page.getByLabel("Sleep after idle (seconds)").fill("1");
  await page.locator("#model-apply").click();
  await expect(page.locator("#model-error")).toContainText("5–3,600");
  expect(controls.posts).toHaveLength(1);
  await page.getByLabel("Sleep after idle (seconds)").fill("120");
  controls.reject = true;
  await page.locator("#model-apply").click();
  await expect(page.locator("#model-error")).toHaveText(
    "Wait for owned task cleanup.",
  );
  await expect(page.getByLabel("Prompt cache limit (MiB)")).toHaveValue("256");
  controls.reject = false;
  await page.locator("#model-apply").click();
  await expect(page.locator("#model-effective")).toContainText(
    "256 MiB cache, 120 idle seconds",
  );
  await page.locator("#models-close").click();
  await expect(page.getByLabel("Your input")).toHaveValue("Keep this message");
  await expect(page.locator("#profile")).toHaveValue("tiny");
});

test("old status responses cannot overwrite a completed model action", async ({
  page,
  context,
}) => {
  const { controls } = await modelFixture(context);
  await page.goto("http://127.0.0.1:49991/");
  await page.locator("#models-toggle").click();
  await expect(page.locator("#model-status")).toHaveText("Loaded");
  let release;
  controls.getWait = new Promise((resolve) => {
    release = resolve;
  });
  await expect.poll(() => controls.getStarted).toBe(true);
  await page.locator("#model-unload").click();
  await expect(page.locator("#model-status")).toHaveText("Unloaded");
  controls.getWait = null;
  release();
  await page.waitForTimeout(300);
  await expect(page.locator("#model-status")).toHaveText("Unloaded");
  await expect(page.locator("#model-unload")).toBeDisabled();
});

test("unavailable model status is visible without breaking chat and recovers", async ({
  page,
  context,
}) => {
  const { controls, models } = await modelFixture(context);
  await page.goto("http://127.0.0.1:49991/");
  await page.locator("#models-toggle").click();
  await expect(page.locator("#model-status")).toHaveText("Loaded");
  controls.fail = true;
  await expect(page.locator("#model-status")).toHaveText("Status unavailable");
  await expect(page.locator("#model-load")).toBeDisabled();
  await expect(page.locator("#composer-model-status")).toContainText(
    "Status unavailable",
  );
  await expect(page.locator("#connection")).toContainText("Connected");
  controls.fail = false;
  models[0].state = "sleeping";
  await expect(page.locator("#model-status")).toHaveText("Sleeping");
  await expect(page.locator("#model-error")).toBeEmpty();
});

test("model dialog returns focus to its mobile composer opener", async ({
  page,
  context,
}) => {
  await modelFixture(context);
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto("http://127.0.0.1:49991/");
  await expect(page.locator("#composer-model-status")).toBeVisible();
  await page.locator("#composer-model-status").click();
  await expect(
    page.getByRole("dialog", { name: "Local models" }),
  ).toBeVisible();
  expect(
    await page
      .locator("#model-manager")
      .evaluate((node) => node.scrollWidth <= node.clientWidth),
  ).toBe(true);
  await page.keyboard.press("Escape");
  await expect(page.locator("#composer-model-status")).toBeFocused();
});

async function chatFixture(
  context,
  { lose = "", supported = true, busy = false, python = false } = {},
) {
  const state = await fixture(context, false);
  const chats = new Map();
  const posts = [];
  let lost = false;
  const controls = { busy, wait: null, waitAction: null, rejectInput: false };
  await context.route("**/bootstrap", (route) =>
    route.fulfill({
      json: {
        api_version: 1,
        capabilities: { conversations: true },
        projects: [{ id: "local", name: "Public chat fixtures" }],
        profiles: [
          {
            id: "tiny",
            project_id: "local",
            name: "Controlled chat",
            settings,
            ...(python ? { python_profile_id: "python" } : {}),
            ...(supported === undefined
              ? {}
              : { conversation_supported: supported }),
          },
          ...(python
            ? [
                {
                  id: "python",
                  project_id: "local",
                  name: "Approved Python",
                  settings,
                  conversation_supported: true,
                  python_enabled: true,
                },
              ]
            : []),
        ],
      },
    }),
  );
  await context.route("**/conversations**", async (route) => {
    const parts = new URL(route.request().url()).pathname.split("/");
    const action = parts[5] || (parts.length === 4 ? "create" : "get");
    const post = route.request().method() === "POST";
    const body = post ? route.request().postDataJSON() : null;
    if (post) posts.push({ action, body: structuredClone(body) });
    if (parts.length === 4 && !post)
      return route.fulfill({
        json: {
          api_version: 1,
          conversations: [...chats.values()].map(
            ({ tasks, inputs, ...chat }) => chat,
          ),
          notices: [],
        },
      });
    if (action === "create" && !chats.has(body.id))
      chats.set(body.id, {
        ...body,
        parent: null,
        tasks: [],
        inputs: [],
        workspace_notice: "Public fixture",
      });
    const chat = chats.get(
      body?.id && action === "create" ? body.id : parts[4],
    );
    if (action === "enable-python") {
      if (controls.wait) await controls.wait;
      chat.profile_id = body.profile_id;
    }
    if (action === "input" && controls.rejectInput)
      return route.fulfill({
        status: 409,
        json: {
          error: {
            code: "stale_conversation",
            message:
              "Conversation advanced; review its latest task before submitting.",
          },
        },
      });
    if (action === "input" && !chat.inputs.some((i) => i.id === body.id))
      chat.inputs.push({ ...body, state: "queued" });
    if (action === "apply") {
      if (controls.busy)
        return route.fulfill({
          status: 409,
          json: {
            error: {
              message:
                "Worker busy. Message held; send it after the worker settles.",
            },
          },
        });
      const input = chat.inputs.find((i) => i.id === body.id);
      if (input.state === "removed")
        return route.fulfill({
          status: 409,
          json: {
            error: {
              code: "input_removed",
              message: "Removed input cannot be applied.",
            },
          },
        });
      if (input.state !== "applied") {
        const task = {
          ...structuredClone(completed),
          id: `reply-${body.id}`,
          prompt: input.prompt,
          title: input.prompt,
          ancestry: {
            kind: "conversation",
            conversation_id: chat.id,
            message_id: input.id,
          },
        };
        task.evidence.outputs = [
          { input: input.prompt, text: `Fixture answer: ${input.prompt}` },
        ];
        state.tasks.unshift(task);
        chat.tasks.push(task);
        input.state = "applied";
        input.task_id = task.id;
      }
    }
    if (action === "remove")
      chat.inputs.find((i) => i.id === body.id).state = "removed";
    if (
      post &&
      controls.wait &&
      (!controls.waitAction || controls.waitAction === action)
    )
      await controls.wait;
    if (post && action === lose && !lost) {
      lost = true;
      return route.abort();
    }
    return route.fulfill({ json: { api_version: 1, conversation: chat } });
  });
  return { state, chats, posts, controls };
}

test("chat history sorts by recorded activity across polling, follow-ups and reload", async ({
  page,
  context,
}) => {
  const { chats, state } = await chatFixture(context);
  const stamp = (day) => `2026-10-${day}T12:00:00+00:00`;
  const addChat = (id, title, day) => {
    const chat = {
      id,
      title,
      project_id: "local",
      profile_id: "tiny",
      parent: null,
      created_at: stamp(day),
      tasks: [],
      inputs: [],
    };
    chats.set(id, chat);
    return chat;
  };
  const old = addChat("old-chat", "Old chat with recent messages", "02");
  addChat("old-empty", "Old empty chat", "01");
  const other = addChat("other-chat", "Other chat", "04");
  addChat("new-empty", "New empty chat", "12");
  const addRun = (chat, id, day, status = "completed") => {
    const task = {
      ...structuredClone(completed),
      id,
      status,
      created_at: stamp("03"),
      ended_at: stamp(day),
      ancestry: { conversation_id: chat.id },
    };
    chat.tasks.push(task);
    state.tasks.push(task);
    return task;
  };
  addRun(old, "z-old-run", "05", "failed");
  addRun(other, "other-run", "11");
  addRun(old, "a-new-run", "10");
  state.tasks.push({
    ...structuredClone(completed),
    id: "independent",
    title: "Independent recent run",
    created_at: stamp("09"),
    ended_at: stamp("13"),
    events: [{ seq: 1, state: "completed", at: "2026-10-15T01:00:00+08:00" }],
  });
  state.tasks.push({
    ...structuredClone(completed),
    id: "bad-date",
    title: "Unknown date",
    created_at: "not-a-date",
    ended_at: null,
  });
  const ids = () =>
    page
      .locator("#history button")
      .evaluateAll((buttons) =>
        buttons.map((button) => button.dataset.historyId),
      );
  const expected = [
    "independent",
    "new-empty",
    "other-chat",
    "old-chat",
    "old-empty",
    "bad-date",
    "fixture-prior",
  ];
  await page.goto("http://127.0.0.1:49991/");
  await expect.poll(ids).toEqual(expected);
  const selected = page.locator('#history button[data-history-id="old-chat"]');
  await expect(selected).toContainText("completed");
  await selected.click();
  await expect(page.locator("#page-title")).toHaveText(old.title);
  await page.getByLabel("Your input").fill("A recent follow-up");
  await page.getByRole("button", { name: "Send message", exact: true }).click();
  await expect(page.locator("#answer")).toContainText("A recent follow-up");
  const newest = old.tasks.at(-1);
  newest.created_at = stamp("16");
  newest.ended_at = stamp("16");
  await expect
    .poll(ids)
    .toEqual(["old-chat", ...expected.filter((id) => id !== "old-chat")]);
  await page.getByLabel("Your input").fill("Preserved draft");
  await selected.focus();
  const inventoryPoll = page.waitForResponse(
    (response) => new URL(response.url()).pathname === "/api/v1/tasks",
  );
  state.tasks.reverse(); // A service restart may return UUID/directory order.
  await inventoryPoll;
  await expect(selected).toBeFocused();
  await expect(selected).toHaveAttribute("aria-current", "true");
  await page.reload();
  await expect
    .poll(ids)
    .toEqual(["old-chat", ...expected.filter((id) => id !== "old-chat")]);
  await expect(page.getByLabel("Your input")).toHaveValue("Preserved draft");
});

test("Python enabling keeps this chat and draft, and blocks Send until acknowledged", async ({
  page,
  context,
}) => {
  const { chats, posts, controls } = await chatFixture(context, {
    python: true,
  });
  await page.goto("http://127.0.0.1:49991/");
  await page.getByLabel("Your input").fill("Write Python first");
  await page.getByRole("button", { name: "Send message", exact: true }).click();
  await expect(page.locator("#answer")).toContainText("Write Python first");
  const chat = [...chats.values()][0];
  const initial = posts.length;
  let release;
  controls.wait = new Promise((resolve) => {
    release = resolve;
  });
  controls.waitAction = "enable-python";
  await page.getByLabel("Your input").fill("Run the code now");
  await page
    .getByRole("button", {
      name: "Enable Python · ask before each run",
      exact: true,
    })
    .click();
  await expect(page.locator("#submit")).toBeDisabled();
  await page.getByLabel("Your input").press("Enter");
  await page.waitForTimeout(150);
  expect(posts.slice(initial).map((p) => p.action)).toEqual(["enable-python"]);
  expect(chat.profile_id).toBe("tiny");
  release();
  controls.wait = null;
  await expect(page.locator("#python-scope")).toContainText("Python enabled");
  await expect(page.locator("#submit")).toBeEnabled();
  await expect(page.getByLabel("Your input")).toHaveValue("Run the code now");
  expect(chats.size).toBe(1);
  expect(chat.tasks).toHaveLength(1);
  expect(chat.profile_id).toBe("python");
  await expect(page.locator("#conversation-history")).toContainText(
    "Write Python first",
  );
  expect(posts.at(-1).body.head).toBe(chat.tasks[0].id);
});

test("Python proposal is exact inert code and activity respects collapse after polling", async ({
  page,
  context,
}) => {
  const state = await fixture(context);
  const task = {
    ...structuredClone(completed),
    id: "python-proof",
    status: "running",
    events: [{ seq: 1, state: "running" }],
    operations: [
      {
        id: "d".repeat(64),
        state: "pending",
        proposal: {
          tool: "run_python",
          arguments: { code: 'print("<img src=x>")\nprint(333 * 444)' },
          timeout_s: 10,
        },
      },
    ],
    progress: {
      version: 1,
      seq: 1,
      requests: [
        {
          request_id: "python-r",
          text: "",
          state: "settled",
          tools: [
            {
              call_id: "code",
              name: "run_python",
              arguments: '{"code":"print(333 * 444)"}',
              status: "pending",
              attempted: false,
              result: null,
            },
          ],
        },
      ],
    },
  };
  state.tasks.push(task);
  await page.goto("http://127.0.0.1:49991/#python-proof");
  await expect(page.locator("#operations")).toContainText(
    'print("<img src=x>")',
  );
  await expect(page.locator("#operations img")).toHaveCount(0);
  await expect(page.locator("#operations")).toContainText(
    "no network or host files",
  );
  await expect(page.locator("#activity-details")).toHaveAttribute("open", "");
  await page.locator("#activity-details > summary").click();
  await page.waitForTimeout(600);
  await expect(page.locator("#activity-details")).not.toHaveAttribute("open");
  await page.getByLabel("Your input").fill("Preserved after denial");
  await page
    .getByRole("button", { name: "Deny this action", exact: true })
    .click();
  await expect(page.locator("#operations")).toContainText("denied");
  await expect(page.getByLabel("Your input")).toHaveValue(
    "Preserved after denial",
  );
});

test("chat-first Send, follow-up, searchable history, themes and supplied logos", async ({
  page,
  context,
}, testInfo) => {
  const { chats, posts, state } = await chatFixture(context);
  await page.goto("http://127.0.0.1:49991/");
  await expect(page.locator("#inspector")).toBeHidden();
  for (const name of ["apollo", "diana", "hebe"]) {
    await expect
      .poll(() =>
        page
          .locator(`.systems img[src="/${name}.png"]`)
          .evaluate((img) => img.naturalWidth),
      )
      .toBeGreaterThan(0);
  }
  await page.locator("#prompt").fill("First public question");
  await page.locator("#prompt").press("Enter");
  await expect(page.locator("#answer")).toContainText("First public question");
  await expect(page.locator("#prompt")).toHaveValue("");
  const first = [...chats.values()][0];
  await page.locator("#prompt").fill("A follow-up");
  await page.getByRole("button", { name: "Send message", exact: true }).click();
  await expect(page.locator("#answer")).toContainText("A follow-up");
  expect(first.tasks).toHaveLength(2);
  expect(
    posts.filter((p) => p.action === "input").map((p) => p.body.head),
  ).toEqual([null, first.tasks[0].id]);
  await expect(page.locator("#conversation-history .user-message")).toHaveCount(
    2,
  );
  await expect(page.locator("#history button")).toHaveCount(2); // chat + independent fixture
  await page.locator("#prompt").fill("First chat draft");
  await page.locator("#new-task").click();
  await page.locator("#prompt").fill("Second separate chat");
  await page.locator("#prompt").press("Enter");
  await expect(page.locator("#answer")).toContainText("Second separate chat");
  await expect(page.locator("#conversation-history")).not.toContainText(
    "A follow-up",
  );
  await page.locator("#history-search").fill("First public");
  await expect(page.locator("#history button")).toHaveCount(1);
  await page.locator("#history button").click();
  await expect(page.locator("#prompt")).toHaveValue("First chat draft");
  await expect(page.locator("#conversation-history .user-message")).toHaveCount(
    2,
  );
  await expect(page.locator("#conversation-history")).not.toContainText(
    "Second separate chat",
  );
  const before = posts.length;
  await page.locator("#theme-toggle").click();
  const theme = await page.locator("html").getAttribute("data-theme");
  await page.screenshot({ path: testInfo.outputPath("chat-theme.png") });
  await page.reload();
  await expect(page.locator("html")).toHaveAttribute("data-theme", theme);
  await expect(page.locator("#page-title")).toHaveText("First public question");
  await expect(page.locator("#prompt")).toHaveValue("First chat draft");
  expect(posts).toHaveLength(before);
  expect(state.count()).toBe(0);
  await page.setViewportSize({ width: 390, height: 844 });
  await expect(page.locator("#sidebar")).toBeHidden();
  await page.getByRole("button", { name: "Toggle chat history" }).click();
  await expect(page.locator("#sidebar")).toBeVisible();
  await page.locator("#history button").first().click();
  await expect(page.locator("#sidebar")).toBeHidden();
  await page.screenshot({ path: testInfo.outputPath("chat-mobile.png") });
  await page.locator("#details-toggle").press("Enter");
  await expect(page.locator("#close-details")).toBeFocused();
  await expect(page.locator("#inspector")).toHaveAttribute(
    "aria-modal",
    "true",
  );
  await page.keyboard.press("Shift+Tab");
  expect(
    await page.evaluate(() =>
      document.getElementById("inspector").contains(document.activeElement),
    ),
  ).toBe(true);
  await page.keyboard.press("Escape");
  await expect(page.locator("#details-toggle")).toBeFocused();
  await expect(page.locator("#workspace")).not.toHaveAttribute("inert");
  expect(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= innerWidth,
    ),
  ).toBe(true);
});

for (const lose of ["create", "input", "apply"])
  test(`lost ${lose} acknowledgement requires explicit retry and never duplicates a run`, async ({
    page,
    context,
  }) => {
    const { chats, posts } = await chatFixture(context, { lose });
    await page.goto("http://127.0.0.1:49991/");
    await page.locator("#prompt").fill("Retry this public question");
    await page.locator("#submit").click();
    await expect(page.locator("#submission-error")).toBeVisible();
    const count = posts.length;
    await page.reload();
    await expect(page.locator("#connection")).toContainText("Connected");
    await page.waitForTimeout(650);
    expect(posts).toHaveLength(count);
    await page.locator("#submit").click();
    await expect(page.locator("#answer")).toContainText(
      "Retry this public question",
    );
    await expect(page.locator("#prompt")).toHaveValue("");
    expect(chats.size).toBe(1);
    const chat = [...chats.values()][0];
    expect(chat.inputs).toHaveLength(1);
    expect(chat.tasks).toHaveLength(1);
    const inputs = posts.filter((p) => p.action === "input");
    for (const input of inputs) expect(input.body).toEqual(inputs[0].body);
    expect(inputs[0].body.head).toBe(null);
    expect(
      await page.evaluate(() =>
        Object.keys(localStorage).filter((k) => k.startsWith("alpha-send:")),
      ),
    ).toEqual([]);
  });

for (const action of ["apply", "remove"])
  test(`pending ${action} acknowledgement cleans retry state after navigation`, async ({
    page,
    context,
  }) => {
    const { chats, posts, controls } = await chatFixture(context, {
      busy: true,
    });
    await page.goto("http://127.0.0.1:49991/");
    await page.locator("#prompt").fill("Held public question");
    await page.locator("#submit").click();
    await expect(page.locator("#submission-error")).toContainText(
      "Worker busy",
    );
    await expect(page.locator("#conversation-pending")).toContainText(
      "Held public question",
    );
    controls.busy = false;
    let release;
    controls.wait = new Promise((resolve) => {
      release = resolve;
    });
    await page
      .getByRole("button", {
        name:
          action === "apply" ? "Send pending message" : "Remove pending input",
        exact: true,
      })
      .click();
    await expect.poll(() => posts.at(-1).action).toBe(action);
    await page.locator("#new-task").click();
    await page.locator("#prompt").fill("Another draft");
    release();
    controls.wait = null;
    await expect
      .poll(() =>
        page.evaluate(
          () =>
            Object.keys(localStorage).filter((k) => k.startsWith("alpha-send:"))
              .length,
        ),
      )
      .toBe(0);
    await expect(page.locator("#prompt")).toHaveValue("Another draft");
    await page.locator("#submit").click();
    await expect(page.locator("#answer")).toContainText("Another draft");
    expect(chats.size).toBe(2);
  });

test("Enter during IME composition does not send; Shift+Enter adds a line", async ({
  page,
  context,
}) => {
  const { posts } = await chatFixture(context);
  await page.goto("http://127.0.0.1:49991/");
  await page.locator("#prompt").fill("中文问题");
  await page
    .locator("#prompt")
    .dispatchEvent("keydown", { key: "Enter", isComposing: true });
  await page
    .locator("#prompt")
    .dispatchEvent("keydown", { key: "Enter", keyCode: 229 });
  await page.locator("#prompt").press("Shift+Enter");
  expect(posts).toHaveLength(0);
  await expect(page.locator("#prompt")).toHaveValue("中文问题\n");
  await page.locator("#prompt").press("Enter");
  await expect(page.locator("#answer")).toContainText("中文问题");
});

test("unsupported profile stays explicit and independent", async ({
  page,
  context,
}) => {
  const { state, posts } = await chatFixture(context, { supported: false });
  await page.goto("http://127.0.0.1:49991/");
  await expect(page.locator("#input-mode-note")).toContainText(
    "Independent execution",
  );
  await page.locator("#prompt").fill("A scoped task");
  await page.locator("#submit").click();
  await expect(page.locator("#task-status")).toHaveText("running");
  expect(state.count()).toBe(1);
  expect(posts).toHaveLength(0);
});

test("polling discovers the first reply before its delayed ACK without retaining a resend draft", async ({
  page,
  context,
}) => {
  const { chats, controls } = await chatFixture(context);
  let release;
  controls.wait = new Promise((resolve) => {
    release = resolve;
  });
  controls.waitAction = "apply";
  await page.goto("http://127.0.0.1:49991/");
  await page.locator("#prompt").fill("Delayed acknowledgement");
  await page.locator("#submit").click();
  await expect(page.locator("#answer")).toContainText(
    "Delayed acknowledgement",
  );
  release();
  await expect(page.locator("#prompt")).toHaveValue("");
  expect([...chats.values()][0].tasks).toHaveLength(1);
});

test("a lost Remove ACK is reconciled without dispatch and allows a corrected message", async ({
  page,
  context,
}) => {
  const { chats, controls } = await chatFixture(context, {
    busy: true,
    lose: "remove",
  });
  await page.goto("http://127.0.0.1:49991/");
  await page.locator("#prompt").fill("Remove this queued message");
  await page.locator("#submit").click();
  await expect(page.locator("#submission-error")).toContainText("Worker busy");
  await page.getByRole("button", { name: "Remove pending input" }).click();
  await expect(page.locator("#conversation-pending")).toBeEmpty();
  await page.reload();
  await expect(page.locator("#connection")).toContainText("Connected");
  controls.busy = false;
  await page.locator("#prompt").fill("Corrected message");
  await page.locator("#submit").click();
  await expect(page.locator("#answer")).toContainText("Corrected message");
  expect([...chats.values()][0].tasks).toHaveLength(1);
});

test("blank input and definitively rejected input can be corrected", async ({
  page,
  context,
}) => {
  const { posts, controls } = await chatFixture(context);
  await page.goto("http://127.0.0.1:49991/");
  await page.locator("#prompt").fill("   ");
  await page.locator("#submit").click();
  await expect(page.locator("#submission-error")).toContainText(
    "Enter a message",
  );
  expect(posts).toHaveLength(0);
  controls.rejectInput = true;
  await page.locator("#prompt").fill("Stale message");
  await page.locator("#submit").click();
  await expect(page.locator("#submission-error")).toContainText(
    "Conversation advanced",
  );
  controls.rejectInput = false;
  await page.locator("#prompt").fill("Corrected message");
  await page.locator("#submit").click();
  await expect(page.locator("#answer")).toContainText("Corrected message");
});

test("selecting an old chat turn never shows the newer answer while its request is delayed", async ({
  page,
  context,
}) => {
  const { chats } = await chatFixture(context);
  await page.goto("http://127.0.0.1:49991/");
  for (const prompt of ["Earlier answer", "Later answer"]) {
    await page.locator("#prompt").fill(prompt);
    await page.locator("#submit").click();
    await expect(page.locator("#answer")).toContainText(prompt);
    await expect(page.locator("#prompt")).toHaveValue("");
  }
  const first = [...chats.values()][0].tasks[0];
  let release;
  const gate = new Promise((resolve) => {
    release = resolve;
  });
  await context.route(`**/tasks/${first.id}/events?after=0`, async (route) => {
    await gate;
    await route.fallback();
  });
  await page
    .locator("#conversation-history > section")
    .first()
    .getByRole("button", { name: "View run details · completed" })
    .click();
  await expect(page.locator("#answer")).toContainText("Earlier answer");
  await expect(page.locator("#task-id")).toHaveText(first.id);
  const prompts = await page
    .locator("#conversation-history .user-message pre")
    .allTextContents();
  expect(prompts.map((text) => text.trim())).toEqual([
    "Earlier answer",
    "Later answer",
  ]);
  release();
});

test("streaming follows the chat viewport only when the reader is at its bottom", async ({
  page,
  context,
}) => {
  const state = await fixture(context, false);
  const task = state.tasks[0];
  task.prompt = "Public prompt\n".repeat(35);
  task.status = "running";
  task.evidence.outputs = [];
  task.progress = {
    requests: [
      { text: "First streamed line\n", state: "receiving", tools: [] },
    ],
  };
  await page.setViewportSize({ width: 1440, height: 700 });
  await page.goto("http://127.0.0.1:49991/#fixture-prior");
  await expect(page.locator("#answer")).toContainText("First streamed line");
  await page.locator("#chat-scroll").evaluate((node) => {
    node.scrollTop = node.scrollHeight;
  });
  task.progress.requests[0].text += "Additional streamed line\n".repeat(6);
  await expect(page.locator("#answer")).toContainText("Additional");
  await expect
    .poll(() =>
      page
        .locator("#chat-scroll")
        .evaluate(
          (node) => node.scrollHeight - node.scrollTop - node.clientHeight,
        ),
    )
    .toBeLessThan(40);
  await page.locator("#chat-scroll").evaluate((node) => {
    node.scrollTop = 0;
  });
  task.progress.requests[0].text += "Newest line\n".repeat(4);
  await expect(page.locator("#answer")).toContainText("Newest");
  expect(
    await page.locator("#chat-scroll").evaluate((node) => node.scrollTop),
  ).toBe(0);
});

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
  await page.locator("#prompt").press("Shift+Enter");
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
  const state = await fixture(context, false);
  await page.setViewportSize({ width: 1024, height: 760 });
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
  await page.locator("#activity-details > summary").click();
  await expect(page.locator("#inspector")).toBeHidden();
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
  await expect(page.locator("#inspector")).toBeVisible();
  await expect(page.locator("#artifact-content")).toHaveText(
    "Canonical late-evidence trajectory",
  );
  await expect(page.locator("#close-artifact")).toBeFocused();
  await expect(page.locator("#artifact-panel")).toBeInViewport();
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
  await page.getByRole("button", { name: "New chat", exact: true }).click();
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

async function fixture(context, advanced = true) {
  // These existing contract tests exercise the evidence controls. Separate
  // chat-first tests below cover the default, closed inspector.
  if (advanced)
    await context.addInitScript(() =>
      document.addEventListener("DOMContentLoaded", () => {
        document.getElementById("details-toggle").click();
        document.getElementById("activity-details").open = true;
      }),
    );
  const tasks = [structuredClone(completed)];
  let submissions = 0,
    disconnected = false;
  await context.route("http://127.0.0.1:49991/**", async (route) => {
    const url = new URL(route.request().url());
    if (!url.pathname.startsWith("/api/")) {
      const name = url.pathname === "/" ? "index.html" : url.pathname.slice(1);
      if (
        ![
          "index.html",
          "app.js",
          "style.css",
          "apollo.png",
          "diana.png",
          "hebe.png",
        ].includes(name)
      )
        return route.fulfill({ status: 404, body: "" });
      return route.fulfill({
        body: await readFile(new URL(name, root)),
        contentType: name.endsWith(".png")
          ? "image/png"
          : name.endsWith(".js")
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
  await expect(page.locator("#conversation-pending")).toBeEmpty();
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
  await page.getByRole("button", { name: "New chat", exact: true }).click();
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
  await page.getByRole("button", { name: "New chat", exact: true }).click();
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
  await page.getByRole("button", { name: "Send message" }).click();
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
  await fixture(context, false);
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto("http://127.0.0.1:49991/");
  await page.getByLabel("Your input").fill("reject");
  await page.getByRole("button", { name: "Send message" }).click();
  await expect(page.locator("#submission-error")).toContainText(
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
  await page.getByRole("button", { name: "Send message" }).click();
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
