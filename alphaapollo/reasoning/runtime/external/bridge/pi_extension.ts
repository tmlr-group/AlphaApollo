// Copyright 2026 TMLR Group
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// Give pi the tools an MCP server offers, since pi has no MCP client.
//
// The client lives here instead, talking to the same server Claude Code and
// Codex spawn: MCP stdio is newline-delimited JSON-RPC and needs four methods,
// which is far less code than a second server would be.
//
// Tools register under their plain names, which is why bridging pi is worth
// doing at all: its seven built-in ids are exactly this repository's
// PUBLIC_TOOL_IDS, so the model sees `bash`, not `mcp__alphaapollo__bash`.
//
// Server declarations arrive as JSON in ALPHAAPOLLO_MCP_SERVERS -- the same
// `mcpServers` shape the other agents take, written by PiSession, because pi
// cannot pass arguments to an extension. Stdio only.

import type { ImageContent, TextContent } from "@earendil-works/pi-ai";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { spawn, type ChildProcess } from "node:child_process";
import { constants } from "node:fs";
import { lstat, open, realpath, unlink } from "node:fs/promises";
import { dirname, isAbsolute, relative, resolve } from "node:path";

const ENV_KEY = "ALPHAAPOLLO_MCP_SERVERS";
const INITIAL_CONTENT_ENV_KEY = "ALPHAAPOLLO_INITIAL_CONTENT_PATH";
const MAX_INITIAL_CONTENT_BYTES = 8 * 1024 * 1024;
const MCP_ERROR_DETAILS_KEY = "alphaapolloMcpError";

interface StdioServer {
  command: string;
  args?: string[];
  env?: Record<string, string>;
}

interface McpContentBlock {
  type: string;
  text?: string;
  data?: string;
  mimeType?: string;
}

type PiContent = TextContent | ImageContent;

function isMcpErrorDetails(value: unknown): boolean {
  return (
    value !== null &&
    typeof value === "object" &&
    (value as Record<string, unknown>)[MCP_ERROR_DETAILS_KEY] === true
  );
}

function isPiContent(block: McpContentBlock): block is PiContent {
  if (block.type === "text") return typeof block.text === "string";
  if (block.type === "image") {
    return typeof block.data === "string" && typeof block.mimeType === "string";
  }
  return false;
}

function hasExactKeys(block: Record<string, unknown>, expected: string[]): boolean {
  const actual = Object.keys(block).sort();
  return actual.length === expected.length && actual.every((key, index) => key === expected[index]);
}

function parseInitialContent(serialized: string): PiContent[] {
  let value: unknown;
  try {
    value = JSON.parse(serialized);
  } catch (error) {
    const detail = error instanceof Error ? error.message : error;
    throw new Error(`AlphaApollo initial content is not valid JSON: ${detail}`);
  }
  if (value === null || typeof value !== "object" || Array.isArray(value)) {
    throw new Error("AlphaApollo initial content must be a versioned object");
  }
  const envelope = value as Record<string, unknown>;
  if (
    !hasExactKeys(envelope, ["content", "version"]) ||
    envelope.version !== 1 ||
    !Array.isArray(envelope.content) ||
    envelope.content.length === 0
  ) {
    throw new Error(
      "AlphaApollo initial content must contain version 1 and a non-empty content array",
    );
  }

  return envelope.content.map((block, index): PiContent => {
    if (block === null || typeof block !== "object" || Array.isArray(block)) {
      throw new Error(`AlphaApollo initial content block ${index} must be an object`);
    }
    const record = block as Record<string, unknown>;
    if (record.type === "text") {
      if (!hasExactKeys(record, ["text", "type"]) || typeof record.text !== "string") {
        throw new Error(`AlphaApollo initial text block ${index} has an invalid shape`);
      }
      return { type: "text", text: record.text };
    }
    if (record.type === "image") {
      if (
        !hasExactKeys(record, ["data", "mimeType", "type"]) ||
        typeof record.data !== "string" ||
        record.data.length === 0 ||
        !/^(?:[A-Za-z0-9+/]{4})*(?:[A-Za-z0-9+/]{2}==|[A-Za-z0-9+/]{3}=)?$/.test(
          record.data,
        ) ||
        typeof record.mimeType !== "string" ||
        !/^image\/[A-Za-z0-9.+-]+$/.test(record.mimeType)
      ) {
        throw new Error(`AlphaApollo initial image block ${index} has an invalid shape`);
      }
      return { type: "image", data: record.data, mimeType: record.mimeType };
    }
    throw new Error(`AlphaApollo initial content block ${index} has unsupported type`);
  });
}

async function consumeInitialContent(path: string, cwd: string): Promise<PiContent[]> {
  const canonicalCwd = await realpath(cwd);
  const candidatePath = resolve(canonicalCwd, path);
  const pathFromCwd = relative(canonicalCwd, candidatePath);
  if (!pathFromCwd || isAbsolute(pathFromCwd) || dirname(pathFromCwd) !== ".") {
    throw new Error("AlphaApollo initial content path must be a direct workspace child");
  }

  const pathMetadata = await lstat(candidatePath);
  if (pathMetadata.isSymbolicLink() || !pathMetadata.isFile() || pathMetadata.nlink !== 1) {
    throw new Error("AlphaApollo initial content path must name a single-link regular file");
  }

  const handle = await open(
    candidatePath,
    constants.O_RDONLY | (constants.O_NOFOLLOW ?? 0),
  );
  try {
    const metadata = await handle.stat();
    if (
      !metadata.isFile() ||
      metadata.nlink !== 1 ||
      metadata.dev !== pathMetadata.dev ||
      metadata.ino !== pathMetadata.ino
    ) {
      throw new Error("AlphaApollo initial content file changed before it could be opened");
    }
    if (metadata.size > MAX_INITIAL_CONTENT_BYTES) {
      throw new Error(
        `AlphaApollo initial content exceeds the ${MAX_INITIAL_CONTENT_BYTES}-byte limit`,
      );
    }

    const bytes = Buffer.allocUnsafe(MAX_INITIAL_CONTENT_BYTES + 1);
    let offset = 0;
    while (offset < bytes.length) {
      const chunk = await handle.read(bytes, offset, bytes.length - offset, offset);
      if (chunk.bytesRead === 0) break;
      offset += chunk.bytesRead;
    }
    if (offset > MAX_INITIAL_CONTENT_BYTES) {
      throw new Error(
        `AlphaApollo initial content exceeds the ${MAX_INITIAL_CONTENT_BYTES}-byte limit`,
      );
    }
    const content = parseInitialContent(bytes.subarray(0, offset).toString("utf8"));

    const currentMetadata = await lstat(candidatePath);
    if (
      currentMetadata.isSymbolicLink() ||
      !currentMetadata.isFile() ||
      currentMetadata.nlink !== 1 ||
      currentMetadata.dev !== metadata.dev ||
      currentMetadata.ino !== metadata.ino
    ) {
      throw new Error("AlphaApollo initial content file changed before it could be consumed");
    }
    await unlink(candidatePath);
    return content;
  } finally {
    await handle.close();
  }
}

/** One MCP server over stdio: spawn, request, close. */
class McpStdioClient {
  private child: ChildProcess;
  private buffer = "";
  private nextId = 1;
  private pending = new Map<number, (message: any) => void>();

  constructor(
    readonly label: string,
    server: StdioServer,
  ) {
    this.child = spawn(server.command, server.args ?? [], {
      stdio: ["pipe", "pipe", "inherit"],
      env: { ...process.env, ...(server.env ?? {}) },
    });
    this.child.stdout!.setEncoding("utf8");
    this.child.stdout!.on("data", (chunk: string) => {
      this.buffer += chunk;
      for (let cut = this.buffer.indexOf("\n"); cut >= 0; cut = this.buffer.indexOf("\n")) {
        const line = this.buffer.slice(0, cut).trim();
        this.buffer = this.buffer.slice(cut + 1);
        if (line) this.deliver(JSON.parse(line));
      }
    });
    // Without this a dead server leaves every call hanging until pi's timeout.
    this.child.on("exit", (code) => {
      for (const waiter of this.pending.values())
        waiter({ error: { message: `server exited (${code})` } });
      this.pending.clear();
    });
  }

  private deliver(message: any): void {
    // Server-initiated requests need no answer: this client advertises no
    // capabilities, so nothing should be asking it for one.
    const waiter = this.pending.get(message.id);
    if (!waiter) return;
    this.pending.delete(message.id);
    waiter(message);
  }

  private request(method: string, params: Record<string, unknown> = {}): Promise<any> {
    const id = this.nextId++;
    return new Promise((resolve, reject) => {
      this.pending.set(id, (message) =>
        message.error
          ? reject(new Error(`${this.label}: ${message.error.message ?? "MCP error"}`))
          : resolve(message.result),
      );
      this.child.stdin!.write(`${JSON.stringify({ jsonrpc: "2.0", id, method, params })}\n`);
    });
  }

  async initialize(): Promise<void> {
    await this.request("initialize", {
      protocolVersion: "2025-06-18",
      capabilities: {},
      clientInfo: { name: "alphaapollo-pi-extension", version: "1" },
    });
    this.child.stdin!.write(
      `${JSON.stringify({ jsonrpc: "2.0", method: "notifications/initialized" })}\n`,
    );
  }

  async listTools(): Promise<
    Array<{ name: string; description?: string; inputSchema: Record<string, unknown> }>
  > {
    return (await this.request("tools/list"))?.tools ?? [];
  }

  callTool(
    name: string,
    args: unknown,
  ): Promise<{ content?: McpContentBlock[]; isError?: boolean }> {
    return this.request("tools/call", { name, arguments: args ?? {} });
  }

  close(): void {
    this.child.stdin!.end();
    this.child.kill();
  }
}

export default async function (pi: ExtensionAPI) {
  const declared = JSON.parse(process.env[ENV_KEY] ?? "{}") as Record<string, StdioServer>;
  const initialContentPath = process.env[INITIAL_CONTENT_ENV_KEY];
  const clients: McpStdioClient[] = [];
  const owners = new Map<string, string>();
  let initialContent: PiContent[] | undefined;
  let initialContentRejected = false;
  let initialContentInjected = false;

  if (initialContentPath !== undefined) {
    // The input hook runs before model validation and _runAgentPrompt.  Pi
    // catches before_agent_start failures and continues, so sidecar I/O must
    // happen here to make a malformed observation fail before robot action.
    pi.on("input", async (_event, context) => {
      if (initialContentRejected) return { action: "handled" };
      if (initialContent !== undefined) return { action: "continue" };
      try {
        initialContent = await consumeInitialContent(initialContentPath, context.cwd);
        return { action: "continue" };
      } catch {
        initialContentRejected = true;
        pi.setActiveTools([]);
        return { action: "handled" };
      }
    });

    pi.on("before_agent_start", () => {
      if (initialContent === undefined || initialContentInjected) return;
      initialContentInjected = true;
      return {
        message: {
          customType: "alphaapollo-initial-observation",
          content: initialContent,
          display: false,
        },
      };
    });
  }

  // AgentToolResult has no isError field. Carry MCP's error bit through the
  // private details slot, then translate it in pi's result hook so an error can
  // retain the camera images that arrived beside its diagnostic text.
  pi.on("tool_result", (event) => {
    if (!isMcpErrorDetails(event.details)) return;
    return { isError: true, details: {} };
  });

  for (const [label, server] of Object.entries(declared)) {
    const client = new McpStdioClient(label, server);
    clients.push(client);
    await client.initialize();

    for (const tool of await client.listTools()) {
      const previous = owners.get(tool.name);
      if (previous !== undefined) {
        throw new Error(`tool ${tool.name} is offered by both ${previous} and ${label}`);
      }
      owners.set(tool.name, label);
      pi.registerTool({
        name: tool.name,
        label: tool.name,
        description: tool.description ?? tool.name,
        parameters: tool.inputSchema as any,
        async execute(_toolCallId: string, params: unknown) {
          const result = await client.callTool(tool.name, params);
          // MCP and pi use the same text/image wire shape. Keep both kinds so
          // pi can place returned camera frames in the next model request.
          const content = (result.content ?? []).filter(isPiContent);
          return {
            content,
            details: result.isError ? { [MCP_ERROR_DETAILS_KEY]: true } : {},
          };
        },
      });
    }
  }

  pi.on("session_shutdown", async () => {
    for (const client of clients) client.close();
  });
}
