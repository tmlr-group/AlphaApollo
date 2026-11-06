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
import type { AgentMessage } from "@earendil-works/pi-agent-core";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { spawn, type ChildProcess } from "node:child_process";
import { constants } from "node:fs";
import { lstat, open, realpath, unlink } from "node:fs/promises";
import { dirname, isAbsolute, relative, resolve } from "node:path";

const ENV_KEY = "ALPHAAPOLLO_MCP_SERVERS";
const INITIAL_CONTENT_ENV_KEY = "ALPHAAPOLLO_INITIAL_CONTENT_PATH";
const IMAGE_HISTORY_ENV_KEY = "ALPHAAPOLLO_PI_IMAGE_HISTORY_MESSAGES";
const SAMPLING_ENV_KEY = "ALPHAAPOLLO_PI_SAMPLING";
const SAMPLING_APPLIED_PREFIX = "ALPHAAPOLLO_PI_SAMPLING_APPLIED:";
const SAMPLING_FAILURE_PREFIX = "ALPHAAPOLLO_PI_SAMPLING_FAILURE:";
const COMPACTION_USAGE_PREFIX = "ALPHAAPOLLO_PI_COMPACTION_USAGE:";
const COMPACTION_RETRY_PREFIX = "ALPHAAPOLLO_PI_COMPACTION_RETRY:";
const COMPACTION_FAILURE_PREFIX = "ALPHAAPOLLO_PI_COMPACTION_FAILURE:";
const IMAGE_EVIDENCE_DETAILS_KEY = "alphaapolloImageEvidence";
const IMAGE_ISOLATION_ERROR_DETAILS_KEY = "alphaapolloImageIsolationError";
const IMAGE_ISOLATION_STDERR_PREFIX = "ALPHAAPOLLO_PI_IMAGE_ISOLATION_FAILURE:";
const MAX_INITIAL_CONTENT_BYTES = 8 * 1024 * 1024;
const MAX_BUFFERED_TOOL_IMAGE_RESULTS = 128;
const OMITTED_IMAGES_TEXT = "[earlier image content omitted]";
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
type ImageIsolationFailureReason =
  | "duplicate_tool_call_id"
  | "pending_image_limit_exceeded"
  | "internal_image_isolation_error";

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

function messageContent(message: AgentMessage): unknown {
  if (message === null || typeof message !== "object" || !("content" in message)) {
    return undefined;
  }
  return (message as { content?: unknown }).content;
}

function hasImages(message: AgentMessage): boolean {
  const content = messageContent(message);
  return (
    Array.isArray(content) &&
    content.some(
      (block) =>
        block !== null &&
        typeof block === "object" &&
        (block as { type?: unknown }).type === "image",
    )
  );
}

function withoutImages(message: AgentMessage): AgentMessage {
  const content = messageContent(message);
  if (!Array.isArray(content)) return message;
  const kept = content.filter(
    (block) =>
      block === null ||
      typeof block !== "object" ||
      (block as { type?: unknown }).type !== "image",
  );
  kept.push({ type: "text", text: OMITTED_IMAGES_TEXT });
  return { ...message, content: kept } as AgentMessage;
}

function withoutPiImages(content: PiContent[]): PiContent[] {
  const kept = content.filter((block) => block.type !== "image");
  if (kept.length === content.length) return content;
  return [...kept, { type: "text", text: OMITTED_IMAGES_TEXT }];
}

function imageEvidenceDetails(content: PiContent[]): Record<string, unknown> | undefined {
  const images = content.flatMap((block, index) =>
    block.type === "image"
      ? [
          {
            type: "image",
            contentIndex: index,
            mimeType: block.mimeType,
            base64Chars: block.data.length,
            dataOmitted: true,
          },
        ]
      : [],
  );
  if (images.length === 0) return undefined;
  return { [IMAGE_EVIDENCE_DETAILS_KEY]: { version: 1, images } };
}

function restoreInitialObservation(
  messages: AgentMessage[],
  initialContent: PiContent[] | undefined,
): AgentMessage[] {
  if (initialContent === undefined) return messages;
  return messages.map((message) => {
    if (message === null || typeof message !== "object") return message;
    const customType = (message as { customType?: unknown }).customType;
    return customType === "alphaapollo-initial-observation"
      ? ({ ...message, content: initialContent } as AgentMessage)
      : message;
  });
}

function restoreBufferedToolImages(
  messages: AgentMessage[],
  bufferedToolContent: Map<string, PiContent[]>,
  keep: number,
): AgentMessage[] {
  const retained = new Set<string>();
  for (let index = messages.length - 1; index >= 0 && retained.size < keep; index -= 1) {
    const message = messages[index];
    if (message === null || typeof message !== "object") continue;
    const record = message as { role?: unknown; toolCallId?: unknown };
    if (
      record.role === "toolResult" &&
      typeof record.toolCallId === "string" &&
      bufferedToolContent.has(record.toolCallId)
    ) {
      retained.add(record.toolCallId);
    }
  }
  for (const toolCallId of bufferedToolContent.keys()) {
    if (!retained.has(toolCallId)) bufferedToolContent.delete(toolCallId);
  }
  return messages.map((message) => {
    if (message === null || typeof message !== "object") return message;
    const record = message as { role?: unknown; toolCallId?: unknown };
    if (record.role !== "toolResult" || typeof record.toolCallId !== "string") {
      return message;
    }
    const content = bufferedToolContent.get(record.toolCallId);
    return content === undefined ? message : ({ ...message, content } as AgentMessage);
  });
}

function rememberToolImages(
  bufferedToolContent: Map<string, PiContent[]>,
  toolCallId: string,
  content: PiContent[],
): void {
  if (!content.some((block) => block.type === "image")) return;
  bufferedToolContent.set(toolCallId, content);
}

function imageIsolationFailure(
  content: PiContent[],
  reason: ImageIsolationFailureReason,
): { content: PiContent[]; details: Record<string, unknown>; isError: true } {
  return {
    content: withoutPiImages(content),
    details: {
      ...(imageEvidenceDetails(content) ?? {}),
      [IMAGE_ISOLATION_ERROR_DETAILS_KEY]: reason,
    },
    isError: true,
  };
}

function windowImageHistory(messages: AgentMessage[], keep: number): AgentMessage[] {
  let remaining = keep;
  const windowed: AgentMessage[] = [];
  for (let index = messages.length - 1; index >= 0; index -= 1) {
    const message = messages[index];
    if (!hasImages(message)) {
      windowed.push(message);
    } else if (remaining > 0) {
      remaining -= 1;
      windowed.push(message);
    } else {
      windowed.push(withoutImages(message));
    }
  }
  windowed.reverse();
  return windowed;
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
  // PiSession validates these options before starting Pi. Keep this opt-in so
  // configured-default sessions retain the provider's own sampling behavior.
  const samplingRaw = process.env[SAMPLING_ENV_KEY];
  let sampling: Record<string, number> | undefined;
  let samplingFailure: string | undefined;
  if (samplingRaw !== undefined) {
    try {
      sampling = JSON.parse(samplingRaw);
      if (sampling === null || typeof sampling !== "object" || Array.isArray(sampling)) {
        throw new Error("invalid sampling object");
      }
    } catch {
      samplingFailure = "invalid sampling configuration";
    }
  }
  const failSampling = (context: { abort(): void }, reason: string): void => {
    samplingFailure = reason;
    context.abort();
    pi.setActiveTools([]);
    process.exitCode = 1;
    process.stderr.write(`${SAMPLING_FAILURE_PREFIX}${reason}\n`);
  };
  if (samplingRaw !== undefined) {
    const applySampling = (payload: unknown): Record<string, unknown> => {
      if (payload === null || typeof payload !== "object" || Array.isArray(payload)) {
        throw new Error("sampling requires an object payload");
      }
      const result = { ...(payload as Record<string, unknown>), ...sampling };
      if (sampling?.max_tokens !== undefined && "max_completion_tokens" in result) {
        result.max_completion_tokens = sampling.max_tokens;
        delete result.max_tokens;
      }
      process.stderr.write(`${SAMPLING_APPLIED_PREFIX}${JSON.stringify(sampling)}\n`);
      return result;
    };
    pi.on("before_provider_request", (event, context) => {
      if (
        samplingFailure !== undefined ||
        context.model?.api !== "openai-completions" ||
        event.payload === null ||
        typeof event.payload !== "object" ||
        Array.isArray(event.payload)
      ) {
        failSampling(context, samplingFailure ?? "sampling requires openai-completions payloads");
        return null;
      }
      return applySampling(event.payload);
    });
    pi.on("session_before_compact", async (event, context) => {
      // Pi 0.80.10's native summarizer bypasses the Agent's onPayload and
      // message_end hooks. Reuse its compaction algorithm, but account for and
      // configure every summary request just like an ordinary agent request.
      try {
        if (samplingFailure !== undefined || context.model?.api !== "openai-completions") {
          throw new Error(samplingFailure ?? "compaction requires openai-completions");
        }
        const { compact, SettingsManager } = await import("@earendil-works/pi-coding-agent");
        const { streamSimple } = await import("@earendil-works/pi-ai/compat");
        const auth = await context.modelRegistry.getApiKeyAndHeaders(context.model);
        if (!auth.ok) throw new Error(auth.error);
        // Read the same native settings as this session. Provider SDK retries
        // stay disabled below so the native summarization loop owns the budget.
        const retry = SettingsManager.create(context.cwd, undefined, {
          projectTrusted: context.isProjectTrusted(),
        }).getRetrySettings();
        const recordRetry = (record: Record<string, unknown>): void => {
          process.stderr.write(`${COMPACTION_RETRY_PREFIX}${JSON.stringify(record)}\n`);
        };
        const compaction = await compact(
          event.preparation, context.model, auth.apiKey, auth.headers,
          event.customInstructions, event.signal, pi.getThinkingLevel(),
          async (model, messages, options) => {
            const stream = streamSimple(model, messages, {
              ...options, maxRetries: 0, onPayload: applySampling,
            });
            const response = await stream.result();
            process.stderr.write(`${COMPACTION_USAGE_PREFIX}${JSON.stringify({
              provider: response.provider, model: response.model, usage: response.usage,
              stop_reason: response.stopReason,
            })}\n`);
            // Native retryAssistantCall must receive error/abort responses to
            // classify them. Throwing here bypasses its retry policy entirely.
            if (response.stopReason === "error" || response.stopReason === "aborted") {
              return stream;
            }
            if (response.stopReason !== "stop" || !response.content.some(
              (block) => block.type === "text" && block.text.trim().length > 0,
            )) {
              throw new Error("compaction did not produce a complete non-empty summary");
            }
            return stream;
          }, auth.env, retry, {
            onRetryScheduled(attempt, maxAttempts, delayMs, errorMessage) {
              recordRetry({ type: "scheduled", attempt, maxAttempts, delayMs, errorMessage });
            },
            onRetryAttemptStart() {
              recordRetry({ type: "attempt_start" });
            },
            onRetryFinished(success, attempt, errorMessage) {
              recordRetry({ type: "finished", success, attempt, errorMessage });
            },
          },
        );
        return { compaction };
      } catch (error) {
        // Returning cancel is essential: Pi catches handler exceptions and
        // would otherwise fall back to an unconfigured, unaccounted summary.
        samplingFailure = `compaction failed: ${String(error)}`;
        context.abort();
        pi.setActiveTools([]);
        process.exitCode = 1;
        process.stderr.write(`${COMPACTION_FAILURE_PREFIX}${samplingFailure}\n`);
        return { cancel: true };
      }
    });
  }
  const clients: McpStdioClient[] = [];
  const owners = new Map<string, string>();
  let initialContent: PiContent[] | undefined;
  let initialContentRejected = false;
  let initialContentInjected = false;
  const bufferedToolContent = new Map<string, PiContent[]>();
  // Buffer pruning is independent from ID uniqueness. Keep a session-scoped
  // tombstone set so an ID cannot be reused after its pixels leave the bounded
  // provider window and accidentally restore new pixels into an older result.
  const seenToolCallIds = new Set<string>();
  let imageIsolationFailureReason: ImageIsolationFailureReason | undefined;
  const failImageIsolation = (
    context: { abort(): void },
    reason: ImageIsolationFailureReason,
  ): void => {
    bufferedToolContent.clear();
    initialContent = undefined;
    context.abort();
    process.exitCode = 1;
    if (imageIsolationFailureReason === undefined) {
      imageIsolationFailureReason = reason;
      try {
        process.stderr.write(`${IMAGE_ISOLATION_STDERR_PREFIX}${reason}\n`);
      } catch {
        // The non-zero exit remains a process-level failure when stderr is gone.
      }
    }
  };
  const imageHistoryRaw = process.env[IMAGE_HISTORY_ENV_KEY];
  const imageHistoryMessages = imageHistoryRaw === undefined ? undefined : Number(imageHistoryRaw);
  if (
    imageHistoryMessages !== undefined &&
    (!Number.isInteger(imageHistoryMessages) || imageHistoryMessages < 1)
  ) {
    throw new Error(`${IMAGE_HISTORY_ENV_KEY} must be a positive integer`);
  }

  if (imageHistoryMessages !== undefined) {
    pi.on("context", (event, context) => {
      // Keep Pi's canonical JSONL state pixel-free, then restore only the
      // bounded recent observations for the provider request.
      if (imageIsolationFailureReason !== undefined) {
        context.abort();
        return {
          messages: event.messages.map((message) =>
            hasImages(message) ? withoutImages(message) : message,
          ),
        };
      }
      try {
        const withInitialObservation = restoreInitialObservation(
          event.messages,
          initialContent,
        );
        const restored = restoreBufferedToolImages(
          withInitialObservation,
          bufferedToolContent,
          imageHistoryMessages,
        );
        return { messages: windowImageHistory(restored, imageHistoryMessages) };
      } catch {
        // Pi otherwise reports and ignores hook failures, which could continue
        // with unbounded, unsanitized canonical messages.
        failImageIsolation(context, "internal_image_isolation_error");
        return {
          messages: event.messages.map((message) =>
            hasImages(message) ? withoutImages(message) : message,
          ),
        };
      }
    });
  }

  if (initialContentPath !== undefined || samplingRaw !== undefined) {
    // The input hook runs before model validation and _runAgentPrompt.  Pi
    // catches before_agent_start failures and continues, so sidecar I/O must
    // happen here to make a malformed observation fail before robot action.
    pi.on("input", async (_event, context) => {
      if (samplingRaw !== undefined && (
        samplingFailure !== undefined || context.model?.api !== "openai-completions"
      )) {
        failSampling(context, samplingFailure ?? "sampling requires the openai-completions API");
        return { action: "handled" };
      }
      if (initialContentPath === undefined) return { action: "continue" };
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
          content:
            imageHistoryMessages === undefined
              ? initialContent
              : withoutPiImages(initialContent),
          display: false,
          ...(imageHistoryMessages === undefined
            ? {}
            : { details: imageEvidenceDetails(initialContent) }),
        },
      };
    });
  }

  // AgentToolResult has no isError field. Carry MCP's error bit through the
  // private details slot, then translate it in pi's result hook. The same hook
  // removes pixels from canonical state after buffering them for provider-only
  // restoration in the context hook above.
  pi.on("tool_result", (event, context) => {
    try {
      if (imageIsolationFailureReason !== undefined) {
        failImageIsolation(context, imageIsolationFailureReason);
        return imageIsolationFailure(event.content, imageIsolationFailureReason);
      }
      const replacement: {
        content?: PiContent[];
        details?: unknown;
        isError?: boolean;
      } = {};
      if (imageHistoryMessages !== undefined) {
        const hasImage = event.content.some((block) => block.type === "image");
        if (seenToolCallIds.has(event.toolCallId)) {
          failImageIsolation(context, "duplicate_tool_call_id");
          return imageIsolationFailure(event.content, "duplicate_tool_call_id");
        }
        if (hasImage && bufferedToolContent.size >= MAX_BUFFERED_TOOL_IMAGE_RESULTS) {
          failImageIsolation(context, "pending_image_limit_exceeded");
          return imageIsolationFailure(event.content, "pending_image_limit_exceeded");
        }
        seenToolCallIds.add(event.toolCallId);
        rememberToolImages(bufferedToolContent, event.toolCallId, event.content);
        if (hasImage) {
          replacement.content = withoutPiImages(event.content);
          replacement.details = imageEvidenceDetails(event.content);
        }
      }
      if (isMcpErrorDetails(event.details)) {
        replacement.isError = true;
        replacement.details ??= {};
      }
      return Object.keys(replacement).length > 0 ? replacement : undefined;
    } catch {
      failImageIsolation(context, "internal_image_isolation_error");
      return imageIsolationFailure(event.content, "internal_image_isolation_error");
    }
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
    bufferedToolContent.clear();
    seenToolCallIds.clear();
    initialContent = undefined;
    for (const client of clients) client.close();
  });
}
