import assert from "node:assert/strict";
import { access, link, mkdtemp, realpath, rm, symlink, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { createInterface } from "node:readline";
import { fileURLToPath, pathToFileURL } from "node:url";
import { dirname, join, resolve } from "node:path";

const contractPath = fileURLToPath(import.meta.url);

if (process.argv[2] === "--server") {
  const lines = createInterface({ input: process.stdin });
  for await (const line of lines) {
    const request = JSON.parse(line);
    if (request.id === undefined) continue;

    let result;
    if (request.method === "initialize") {
      result = {
        protocolVersion: "2025-06-18",
        capabilities: {},
        serverInfo: { name: "image-contract-fixture", version: "1" },
      };
    } else if (request.method === "tools/list") {
      result = {
        tools: [
          { name: "observe", inputSchema: { type: "object", properties: {} } },
          { name: "fail_observe", inputSchema: { type: "object", properties: {} } },
        ],
      };
    } else if (request.method === "tools/call" && request.params.name === "observe") {
      result = {
        content: [
          { type: "text", text: '{"step":0}' },
          { type: "image", data: "aW1hZ2UtYnl0ZXM=", mimeType: "image/png" },
          { type: "resource_link", uri: "artifact://not-supported-by-pi", name: "raw" },
          { type: "text", text: "wrist camera" },
        ],
        isError: false,
      };
    } else if (request.method === "tools/call" && request.params.name === "fail_observe") {
      result = {
        content: [
          { type: "image", data: "aW1hZ2UtYnl0ZXM=", mimeType: "image/png" },
          { type: "text", text: "camera failed" },
        ],
        isError: true,
      };
    } else {
      throw new Error(`unexpected MCP request: ${line}`);
    }
    process.stdout.write(`${JSON.stringify({ jsonrpc: "2.0", id: request.id, result })}\n`);
  }
} else {
  const root = resolve(dirname(contractPath), "../../../../..");
  const extensionPath = resolve(
    root,
    "alphaapollo/reasoning/agents/external/bridge/pi_extension.ts",
  );
  const { default: loadExtension } = await import(pathToFileURL(extensionPath).href);

  async function load(initialContentPath, servers = {}, imageHistoryMessages) {
    process.env.ALPHAAPOLLO_MCP_SERVERS = JSON.stringify(servers);
    if (initialContentPath === undefined) {
      delete process.env.ALPHAAPOLLO_INITIAL_CONTENT_PATH;
    } else {
      process.env.ALPHAAPOLLO_INITIAL_CONTENT_PATH = initialContentPath;
    }
    if (imageHistoryMessages === undefined) {
      delete process.env.ALPHAAPOLLO_PI_IMAGE_HISTORY_MESSAGES;
    } else {
      process.env.ALPHAAPOLLO_PI_IMAGE_HISTORY_MESSAGES = String(imageHistoryMessages);
    }

    const registered = new Map();
    const handlers = new Map();
    const activeToolSelections = [];
    await loadExtension({
      registerTool(tool) {
        registered.set(tool.name, tool);
      },
      on(event, handler) {
        handlers.set(event, handler);
      },
      setActiveTools(names) {
        activeToolSelections.push(names);
      },
    });
    return { registered, handlers, activeToolSelections };
  }

  async function stillExists(path) {
    try {
      await access(path);
      return true;
    } catch {
      return false;
    }
  }

  // macOS exposes /var as a symlink to /private/var. Match the extension's
  // canonical workspace check so a legitimate direct child remains in scope.
  const cwd = await realpath(await mkdtemp(join(tmpdir(), "alphaapollo-pi-extension-")));
  const validSidecar = join(cwd, "initial-content-valid.json");
  const validContent = [
    { type: "text", text: '{"step":0}' },
    { type: "image", data: "aW1hZ2UtYnl0ZXM=", mimeType: "image/png" },
  ];
  await writeFile(validSidecar, JSON.stringify({ version: 1, content: validContent }));
  const active = await load(validSidecar, {
    fixture: { command: process.execPath, args: [contractPath, "--server"] },
  });
  let outsideCwd;

  try {
    const input = active.handlers.get("input");
    const beforeAgentStart = active.handlers.get("before_agent_start");
    assert.deepEqual(await input({}, { cwd }), { action: "continue" });
    const injected = await beforeAgentStart({}, { cwd });
    assert.deepEqual(injected, {
      message: {
        customType: "alphaapollo-initial-observation",
        content: validContent,
        display: false,
      },
    });
    assert.equal(await stillExists(validSidecar), false);
    assert.deepEqual(await input({}, { cwd }), { action: "continue" });
    assert.equal(await beforeAgentStart({}, { cwd }), undefined);
    assert.deepEqual(active.activeToolSelections, []);

    const observed = await active.registered.get("observe").execute("call-1", {});
    assert.deepEqual(observed, {
      content: [
        { type: "text", text: '{"step":0}' },
        { type: "image", data: "aW1hZ2UtYnl0ZXM=", mimeType: "image/png" },
        { type: "text", text: "wrist camera" },
      ],
      details: {},
    });
    assert.equal(
      await active.handlers.get("tool_result")(
        {
          toolName: "observe",
          content: observed.content,
          details: observed.details,
          isError: false,
        },
        { cwd },
      ),
      undefined,
    );
    const failedObservation = await active.registered.get("fail_observe").execute("call-2", {});
    assert.deepEqual(failedObservation.content, [
      { type: "image", data: "aW1hZ2UtYnl0ZXM=", mimeType: "image/png" },
      { type: "text", text: "camera failed" },
    ]);
    assert.deepEqual(failedObservation.details, { alphaapolloMcpError: true });
    const markedFailure = await active.handlers.get("tool_result")(
      {
        toolName: "fail_observe",
        content: failedObservation.content,
        details: failedObservation.details,
        isError: false,
      },
      { cwd },
    );
    // The bridge marker is kept so the adapter can tell a failed bridged call from
    // a call that pi refused before reaching the bridge.
    assert.deepEqual(markedFailure, { isError: true, details: { alphaapolloMcpError: true } });
    assert.deepEqual({ ...failedObservation, ...markedFailure }, {
      content: [
        { type: "image", data: "aW1hZ2UtYnl0ZXM=", mimeType: "image/png" },
        { type: "text", text: "camera failed" },
      ],
      details: { alphaapolloMcpError: true },
      isError: true,
    });

    const windowedSidecar = join(cwd, "initial-content-windowed.json");
    await writeFile(windowedSidecar, JSON.stringify({ version: 1, content: validContent }));
    const windowed = await load(
      windowedSidecar,
      { fixture: { command: process.execPath, args: [contractPath, "--server"] } },
      2,
    );
    assert.deepEqual(await windowed.handlers.get("input")({}, { cwd }), {
      action: "continue",
    });
    const windowedInitial = await windowed.handlers.get("before_agent_start")({}, { cwd });
    assert.deepEqual(windowedInitial.message.content, [
      { type: "text", text: '{"step":0}' },
      { type: "text", text: "[earlier image content omitted]" },
    ]);
    assert.equal(windowedInitial.message.details.alphaapolloImageEvidence.images.length, 1);

    const canonicalToolMessages = [];
    for (const callId of ["window-1", "window-2", "window-3"]) {
      const result = await windowed.registered.get("observe").execute(callId, {});
      result.content.push({
        type: "image",
        data: "d3Jpc3QtY2FtZXJh",
        mimeType: "image/png",
      });
      const replacement = await windowed.handlers.get("tool_result")(
        {
          toolName: "observe",
          toolCallId: callId,
          content: result.content,
          details: result.details,
          isError: false,
        },
        { abort: () => assert.fail("normal image window must not abort") },
      );
      assert.equal(replacement.content.some((block) => block.type === "image"), false);
      assert.equal(replacement.details.alphaapolloImageEvidence.images.length, 2);
      canonicalToolMessages.push({
        role: "toolResult",
        toolCallId: callId,
        toolName: "observe",
        content: replacement.content,
        isError: false,
      });
    }
    const providerContext = windowed.handlers.get("context")(
      {
        messages: [
          {
            role: "custom",
            customType: "alphaapollo-initial-observation",
            content: windowedInitial.message.content,
          },
          ...canonicalToolMessages,
        ],
      },
      { abort: () => assert.fail("normal image window must not abort") },
    );
    assert.equal(
      providerContext.messages[0].content.some((block) => block.type === "image"),
      false,
    );
    assert.equal(
      providerContext.messages[1].content.some((block) => block.type === "image"),
      false,
    );
    assert.equal(
      providerContext.messages[2].content.some((block) => block.type === "image"),
      true,
    );
    assert.equal(
      providerContext.messages[3].content.some((block) => block.type === "image"),
      true,
    );
    assert.equal(
      providerContext.messages.flatMap((message) => message.content).filter(
        (block) => block.type === "image",
      ).length,
      4,
    );
    await windowed.handlers.get("session_shutdown")?.();

    await assert.rejects(load(undefined, {}, 0), /must be a positive integer/);

    const malformedSidecar = join(cwd, "initial-content-malformed.json");
    await writeFile(
      malformedSidecar,
      JSON.stringify({
        version: 1,
        content: [{ type: "image", data: "not base64!", mimeType: "image/png" }],
      }),
    );
    const malformed = await load(malformedSidecar);
    assert.deepEqual(
      await malformed.handlers.get("input")({}, { cwd }),
      { action: "handled" },
    );
    assert.equal(await stillExists(malformedSidecar), true);
    assert.deepEqual(malformed.activeToolSelections, [[]]);
    assert.equal(await malformed.handlers.get("before_agent_start")({}, { cwd }), undefined);

    const oversizedSidecar = join(cwd, "initial-content-oversized.json");
    await writeFile(oversizedSidecar, "x".repeat(8 * 1024 * 1024 + 1));
    const oversized = await load(oversizedSidecar);
    assert.deepEqual(
      await oversized.handlers.get("input")({}, { cwd }),
      { action: "handled" },
    );
    assert.equal(await stillExists(oversizedSidecar), true);
    assert.deepEqual(oversized.activeToolSelections, [[]]);
    assert.equal(await oversized.handlers.get("before_agent_start")({}, { cwd }), undefined);

    outsideCwd = await mkdtemp(join(tmpdir(), "alphaapollo-pi-extension-outside-"));
    const outsideSidecar = join(outsideCwd, "initial-content.json");
    await writeFile(outsideSidecar, JSON.stringify({ version: 1, content: validContent }));
    const outside = await load(outsideSidecar);
    assert.deepEqual(
      await outside.handlers.get("input")({}, { cwd }),
      { action: "handled" },
    );
    assert.equal(await stillExists(outsideSidecar), true);
    assert.deepEqual(outside.activeToolSelections, [[]]);
    assert.equal(await outside.handlers.get("before_agent_start")({}, { cwd }), undefined);

    const symlinkTarget = join(cwd, "initial-content-symlink-target.json");
    const symlinkSidecar = join(cwd, "initial-content-symlink.json");
    await writeFile(symlinkTarget, JSON.stringify({ version: 1, content: validContent }));
    let symlinkSupported = true;
    try {
      await symlink(symlinkTarget, symlinkSidecar, "file");
    } catch (error) {
      if (!["EPERM", "EACCES", "UNKNOWN"].includes(error?.code)) throw error;
      symlinkSupported = false;
    }
    if (symlinkSupported) {
      const linked = await load(symlinkSidecar);
      assert.deepEqual(await linked.handlers.get("input")({}, { cwd }), {
        action: "handled",
      });
      assert.equal(await stillExists(symlinkSidecar), true);
      assert.deepEqual(linked.activeToolSelections, [[]]);
      assert.equal(await linked.handlers.get("before_agent_start")({}, { cwd }), undefined);
    }

    const hardlinkTarget = join(cwd, "initial-content-hardlink-target.json");
    const hardlinkSidecar = join(cwd, "initial-content-hardlink.json");
    await writeFile(hardlinkTarget, JSON.stringify({ version: 1, content: validContent }));
    await link(hardlinkTarget, hardlinkSidecar);
    const hardlinked = await load(hardlinkSidecar);
    assert.deepEqual(await hardlinked.handlers.get("input")({}, { cwd }), {
      action: "handled",
    });
    assert.equal(await stillExists(hardlinkSidecar), true);
    assert.deepEqual(hardlinked.activeToolSelections, [[]]);
    assert.equal(await hardlinked.handlers.get("before_agent_start")({}, { cwd }), undefined);

    const withoutSidecar = await load(undefined);
    assert.equal(withoutSidecar.handlers.has("input"), false);
    assert.equal(withoutSidecar.handlers.has("before_agent_start"), false);
  } finally {
    await active.handlers.get("session_shutdown")?.();
    if (outsideCwd !== undefined) await rm(outsideCwd, { recursive: true, force: true });
    await rm(cwd, { recursive: true, force: true });
  }
}
