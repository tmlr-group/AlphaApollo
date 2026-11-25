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
import type { ExtensionAPI, ExtensionContext } from "@earendil-works/pi-coding-agent";
import { spawn, type ChildProcess } from "node:child_process";
import { createHash } from "node:crypto";
import { constants, closeSync, fstatSync, lstatSync, openSync, readFileSync, realpathSync, writeSync } from "node:fs";
import { lstat, open, realpath, unlink } from "node:fs/promises";
import { connect } from "node:net";
import { dirname, isAbsolute, relative, resolve } from "node:path";
import { setTimeout as delay } from "node:timers/promises";

const ENV_KEY = "ALPHAAPOLLO_MCP_SERVERS";
// Written by the Runtime's environment socket into Pi's working directory.
const ENVIRONMENT_ENDPOINT = ".alphaapollo-environment.json";
const COMPACTION_SUMMARY_MAX_CHARS = 65536;

// Send the compaction summary to the Environment, which writes it to the
// episode workspace's summary.md. Best effort: it never blocks compaction.
// Only an endpoint that advertises `compaction_summary` is contacted, so runs
// without an episode workspace make no extra connection.
function sendCompactionSummary(summary: string): Promise<void> {
  return new Promise((done) => {
    let endpoint: { host?: unknown; port?: unknown; token?: unknown; compaction_summary?: unknown };
    try {
      endpoint = JSON.parse(readFileSync(resolve(process.cwd(), ENVIRONMENT_ENDPOINT), "utf8"));
    } catch {
      done();
      return;
    }
    const { host, port, token, compaction_summary: accepted } = endpoint ?? {};
    if (accepted !== true || host !== "127.0.0.1" || !Number.isInteger(port) || typeof token !== "string") {
      done();
      return;
    }
    // Cut by code point so a surrogate pair is never split into invalid UTF-8.
    const text = Array.from(summary).slice(0, COMPACTION_SUMMARY_MAX_CHARS).join("");
    const socket = connect({ host, port: port as number });
    const finish = () => { socket.destroy(); done(); };
    socket.setTimeout(5000, finish);
    socket.on("error", finish);
    socket.on("data", (chunk) => { if (chunk.includes(10)) finish(); });
    socket.on("connect", () => {
      socket.write(`${JSON.stringify({
        token, method: "record_compaction_summary", summary: text,
      })}\n`);
    });
  });
}
// The robot compaction guide an Environment with an episode workspace may
// advertise in its endpoint file (driver.options.workspace.memory_aids).
export function endpointCompactionGuide(cwd: string = process.cwd()): string | undefined {
  try {
    const endpoint = JSON.parse(readFileSync(resolve(cwd, ENVIRONMENT_ENDPOINT), "utf8"));
    const guide = endpoint?.compaction_guide;
    return typeof guide === "string" && guide.trim() ? guide : undefined;
  } catch {
    return undefined;
  }
}

type CompactionPreparation = {
  messagesToSummarize: unknown[];
  turnPrefixMessages: unknown[];
  isSplitTurn: boolean;
  [key: string]: unknown;
};

// A robot episode is one long turn: a task message, then tool calls. Pi then
// summarizes the task message alone as "history" (which reads as if nothing
// had happened yet) and the tool calls as a separate split-turn prefix. With
// a guide, both parts are summarized together, and the guide is the custom
// focus Pi appends to its own summary prompt.
export function robotCompactionInputs(
  preparation: CompactionPreparation, customInstructions: string | undefined, guide: string | undefined,
): { preparation: CompactionPreparation; customInstructions: string | undefined; merged: boolean } {
  if (guide === undefined) return { preparation, customInstructions, merged: false };
  const merged = preparation.isSplitTurn && preparation.turnPrefixMessages.length > 0;
  return {
    preparation: merged
      ? {
        ...preparation,
        messagesToSummarize: [...preparation.messagesToSummarize, ...preparation.turnPrefixMessages],
        turnPrefixMessages: [],
        isSplitTurn: false,
      }
      : preparation,
    customInstructions: customInstructions ? `${guide}\n\n${customInstructions}` : guide,
    merged,
  };
}
const INITIAL_CONTENT_ENV_KEY = "ALPHAAPOLLO_INITIAL_CONTENT_PATH";
const IMAGE_HISTORY_ENV_KEY = "ALPHAAPOLLO_PI_IMAGE_HISTORY_MESSAGES";
const IMAGE_HISTORY_SLACK_ENV_KEY = "ALPHAAPOLLO_PI_IMAGE_HISTORY_SLACK";
const SAMPLING_ENV_KEY = "ALPHAAPOLLO_PI_SAMPLING";
const CONTEXT_ENV_KEY = "ALPHAAPOLLO_PI_CONTEXT_LIMIT";
const TOKENIZE_TIMEOUT_ENV_KEY = "ALPHAAPOLLO_PI_TOKENIZE_TIMEOUT_MS";
const AUDIT_ENV_KEY = "ALPHAAPOLLO_PI_AUDIT_PATH";
const MODEL_CALLS_ENV_KEY = "ALPHAAPOLLO_PI_REPORT_MODEL_CALLS";
// Opt-in bound on consecutive follow-ups sent when the model ends a turn
// without a tool call while the bridged episode is still live.
const CONTINUE_LIMIT_ENV_KEY = "ALPHAAPOLLO_PI_CONTINUE_LIMIT";
// Opt-in: reasoning length (characters) after which a reply is checked for a
// degenerate repetition loop. A looping reply is stopped and, within the
// continuation bound, followed by a text-only request for a decision.
const REPETITION_GUARD_ENV_KEY = "ALPHAAPOLLO_PI_REPETITION_GUARD";
const REPETITION_PREFIX = "ALPHAAPOLLO_PI_REPETITION:";
// Opt-in: add wall-clock timing records to the audit file (request sent, first
// streamed delta, reply complete, tool result), so episode time can be split
// into model waiting, model generation and tool execution.
const AUDIT_TIMING_ENV_KEY = "ALPHAAPOLLO_PI_AUDIT_TIMING";
// Fewer missing tokens than this are treated as accounting noise, not a lost answer.
const LOST_TEXT_MIN_TOKENS = 32;
// Opt-in: send reasoning only for the most recent assistant messages. Earlier
// reasoning is dropped from provider requests, never from Pi's session record.
const REASONING_HISTORY_ENV_KEY = "ALPHAAPOLLO_PI_REASONING_HISTORY";
// Opt-in: after this many consecutive tool results without a simulator step the
// tools are withdrawn, so the session ends on the model's next reply instead of
// looping on read-only calls until a wall-clock limit.
const IDLE_LIMIT_ENV_KEY = "ALPHAAPOLLO_PI_IDLE_LIMIT";
const IDLE_LIMIT_PREFIX = "ALPHAAPOLLO_PI_IDLE_LIMIT:";
// Opt-in, with the idle limit: after this many such results the model is told once
// per idle streak, steered into the running loop, that nothing has changed.
const IDLE_NUDGE_ENV_KEY = "ALPHAAPOLLO_PI_IDLE_NUDGE";
// Pi's own workspace tools: they read or change files, never the robot's scene.
const WORKSPACE_TOOL_NAMES = new Set(["read", "bash", "edit", "write", "grep", "find", "ls", "powershell"]);
const IDLE_NUDGE_PREFIX = "ALPHAAPOLLO_PI_IDLE_NUDGE:";
const CONTINUATION_PREFIX = "ALPHAAPOLLO_PI_CONTINUATION:";
// Shared with alphaapollo.reasoning.model_call_clock; the host pauses its budget in between.
const MODEL_CALL_PREFIX = "ALPHAAPOLLO_MODEL_CALL:";
const CONTEXT_BUDGET_PREFIX = "ALPHAAPOLLO_PI_CONTEXT_BUDGET:";
const SAMPLING_APPLIED_PREFIX = "ALPHAAPOLLO_PI_SAMPLING_APPLIED:";
const SAMPLING_FAILURE_PREFIX = "ALPHAAPOLLO_PI_SAMPLING_FAILURE:";
const TOKENIZE_RETRY_PREFIX = "ALPHAAPOLLO_PI_TOKENIZE_RETRY:";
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
// Set by PiSession: gateways keep requests sharing this header value on one
// replica, so a conversation reuses its prefix cache. Transport only.
const CONVERSATION_ID_ENV_KEY = "ALPHAAPOLLO_PI_CONVERSATION_ID";
const CONVERSATION_HEADER = "X-Conversation-ID";
const CONVERSATION_HEADER_PREFIX = "ALPHAAPOLLO_PI_CONVERSATION_HEADER:";

/** Whether a model's endpoint is OpenAI's own API (no vLLM-only request fields). */
export function isOpenAIEndpoint(model: { baseUrl?: string } | undefined): boolean {
  let host = "";
  try { host = new URL(model?.baseUrl ?? "").hostname; } catch { /* no usable endpoint */ }
  return /(^|\.)openai\.com$/i.test(host);
}

/** Set the routing header for an OpenAI-compatible endpoint; OpenAI's own API never gets it. */
export function routeConversation(
  headers: Record<string, string | null>, model: { api?: string; baseUrl?: string } | undefined,
): boolean {
  const id = process.env[CONVERSATION_ID_ENV_KEY];
  if (!id || model?.api !== "openai-completions") return false;
  let host = "";
  try { host = new URL(model.baseUrl ?? "").hostname; } catch { /* no usable endpoint */ }
  if (/(^|\.)openai\.com$/i.test(host)) return false;
  // Header names are case-insensitive: replace an operator-configured spelling.
  for (const name of Object.keys(headers)) {
    if (name.toLowerCase() === CONVERSATION_HEADER.toLowerCase()) delete headers[name];
  }
  headers[CONVERSATION_HEADER] = id;
  return true;
}
const REJECTION_META_KEY = "alphaapollo/rejected-tool-call";

// When /tokenize cannot count (the gateway or a loaded replica keeps failing), the
// request goes on with a conservative estimate instead of ending the episode: no
// new counting attempt starts after this window, ...
const TOKENIZE_RETRY_WINDOW_MS = 20000;
// ... text counts as one token per 2 bytes of its JSON (real text is about 3-4),
// each inline image as this many tokens (a 640x480 camera frame is about 300) ...
const ESTIMATE_BYTES_PER_TOKEN = 2;
const ESTIMATE_IMAGE_TOKENS = 2048;
// ... and at least this many completion tokens stay available.
const ESTIMATE_MIN_COMPLETION_TOKENS = 4096;
// The last request /tokenize counted: an estimate adds only what was appended since.
let lastCounted: { bytes: number; images: number; count: number } | undefined;

/** Bytes of the counted payload without inline image data, and the number of images. */
function payloadSize(countedPayload: Record<string, unknown>): { bytes: number; images: number } {
  let images = 0;
  const text = JSON.stringify(countedPayload, (_key, value) => {
    if (typeof value === "string" && value.startsWith("data:")) {
      images += 1;
      return "";
    }
    return value;
  });
  return { bytes: Buffer.byteLength(text), images };
}

/** A prompt-token estimate that errs high, so less is left for the completion. */
export function estimatePromptTokens(countedPayload: Record<string, unknown>): number {
  const { bytes, images } = payloadSize(countedPayload);
  const last = lastCounted;
  if (last !== undefined && bytes >= last.bytes && images >= last.images) {
    return last.count + Math.ceil((bytes - last.bytes) / ESTIMATE_BYTES_PER_TOKEN) +
      (images - last.images) * ESTIMATE_IMAGE_TOKENS;
  }
  // History was replaced (compaction) or nothing was counted yet.
  return Math.ceil(bytes / ESTIMATE_BYTES_PER_TOKEN) + images * ESTIMATE_IMAGE_TOKENS;
}

/** Forget the last counted request (tests). */
export function resetTokenizeCalibration(): void {
  lastCounted = undefined;
}

/** vLLM counting follows Core's OpenAI-compatible render contract. No history trimming. */
export async function fitContext(
  payload: Record<string, unknown>, context: ExtensionContext, limit: number,
  kind: "generation" | "compaction", signal?: AbortSignal,
  tokenizeTimeoutMs?: number,
): Promise<{ payload: Record<string, unknown>; budget: Record<string, unknown> }> {
  if (tokenizeTimeoutMs !== undefined &&
      (!Number.isSafeInteger(tokenizeTimeoutMs) || tokenizeTimeoutMs < 1 || tokenizeTimeoutMs > 2147483647)) {
    throw new Error("invalid tokenize_timeout_s");
  }
  const model = context.model;
  if (model?.api !== "openai-completions" || model.contextWindow !== limit) {
    throw new Error("context_limit requires a matching openai-completions model contextWindow");
  }
  if (
    "truncate_prompt_tokens" in payload || "extra_body" in payload ||
    ("max_tokens" in payload && "max_completion_tokens" in payload) ||
    (payload.tool_choice !== undefined && payload.tool_choice !== null && payload.tool_choice !== "auto")
  ) {
    throw new Error("context_limit forbids truncation, request overrides and forced tool choice");
  }
  const keys = ["model", "messages", "tools", "chat_template", "chat_template_kwargs",
    "add_generation_prompt", "continue_final_message", "add_special_tokens",
    "media_io_kwargs", "mm_processor_kwargs"];
  const countedPayload = Object.fromEntries(keys.filter((key) => key in payload).map((key) => [key, payload[key]]));
  if (!Array.isArray(payload.messages)) throw new Error("context_limit requires messages");
  countedPayload.messages = payload.messages.map((message) => {
    if (message === null || typeof message !== "object" || Array.isArray(message)) {
      throw new Error("context_limit requires object messages");
    }
    const copy = { ...message } as Record<string, unknown>;
    if (copy.role === "assistant" && copy.reasoning == null && copy.reasoning_content != null) {
      copy.reasoning = copy.reasoning_content;
    }
    return copy;
  });
  countedPayload.chat_template_kwargs = {
    ...(payload.chat_template_kwargs as Record<string, unknown> | undefined),
    documents: payload.documents ?? null, reasoning_effort: payload.reasoning_effort ?? null,
  };
  const url = new URL(model.baseUrl.replace(/\/$/, "").replace(/\/v1$/, "") + "/tokenize");
  if (!["http:", "https:"].includes(url.protocol)) throw new Error("context_limit requires HTTP(S)");
  const auth = await context.modelRegistry.getApiKeyAndHeaders(model);
  if (!auth.ok) throw new Error(auth.error);
  const headers = new Headers(auth.headers);
  headers.set("Content-Type", "application/json");
  if (auth.apiKey && !headers.has("Authorization")) headers.set("Authorization", `Bearer ${auth.apiKey}`);
  const started = performance.now();
  // tokenize_timeout_s bounds each counting attempt; all attempts and their backoff
  // share one deadline of maxAttempts attempt timeouts, inside the outer session clock.
  const maxAttempts = 4;
  const timeoutMs = tokenizeTimeoutMs ?? 60000;
  const deadlineMs = Math.min(2147483647, timeoutMs * maxAttempts);
  const deadline = AbortSignal.timeout(deadlineMs);
  const requestSignal = signal === undefined ? deadline : AbortSignal.any([deadline, signal]);
  const body = JSON.stringify(countedPayload);
  let attempts = 0;
  let retryWaitMs = 0;
  let response: Response | undefined;
  let counted: { count?: unknown; max_model_len?: unknown } | undefined;
  let fallback: string | undefined;
  const callerAborted = () => signal?.aborted === true;
  while (true) {
    if (callerAborted()) signal!.throwIfAborted();
    if (deadline.aborted) {
      fallback = "deadline";
      break;
    }
    attempts += 1;
    // Transient gateway/replica failures (429, 502-504, connection reset, attempt
    // timeout) share one bounded backoff; the deadline or a caller cancel is never retried.
    const attemptSignal = AbortSignal.any([requestSignal, AbortSignal.timeout(timeoutMs)]);
    let attempt: Response | undefined;
    let failure = "attempt timeout";
    try {
      attempt = await fetch(url, { method: "POST", headers, body, signal: attemptSignal });
      if (![429, 502, 503, 504].includes(attempt.status)) {
        if (attempt.ok) counted = await attempt.json();
        response = attempt;
        break;
      }
      failure = `HTTP ${attempt.status}`;
    } catch (error) {
      if (callerAborted()) signal!.throwIfAborted();
      if (!attemptSignal.aborted) {
        if (!(error instanceof TypeError || error instanceof SyntaxError)) throw error;
        failure = error instanceof SyntaxError ? "invalid JSON" : "connection error";
      }
      attempt = undefined;
    }
    // Release the rejected connection before waiting; never replay generation.
    await attempt?.body?.cancel().catch(() => {});
    const retryAfter = attempt?.headers.get("Retry-After") ?? null;
    if (callerAborted()) signal!.throwIfAborted();
    const seconds = retryAfter === null || retryAfter.trim() === "" ? NaN : Number(retryAfter);
    const afterMs = Number.isFinite(seconds) && seconds >= 0 ? seconds * 1000 :
      Math.max(0, Date.parse(retryAfter ?? "") - Date.now()) || 0;
    const baseMs = 250 * 2 ** (attempts - 1);
    const rawWaitMs = Math.max(baseMs, afterMs) + Math.random() * baseMs / 2;
    const elapsedMs = performance.now() - started;
    const pastDeadline = elapsedMs + rawWaitMs >= deadlineMs;
    // No new attempt after the counting deadline or retry window: the estimate takes over.
    const retry = attempts < maxAttempts && !pastDeadline &&
      elapsedMs + rawWaitMs < TOKENIZE_RETRY_WINDOW_MS;
    const waitMs = retry ? rawWaitMs : 0;
    console.error(TOKENIZE_RETRY_PREFIX + JSON.stringify({ kind, attempt: attempts,
      failure, max_attempts: maxAttempts, retry_planned: retry,
      wait_ms: retry ? Math.ceil(waitMs) : 0,
      elapsed_ms: Math.ceil(elapsedMs) }));
    if (!retry) {
      fallback = pastDeadline ? "deadline" : failure;
      break;
    }
    const waiting = performance.now();
    try {
      await delay(waitMs, undefined, { signal: requestSignal });
    } catch (error) {
      if (callerAborted()) signal!.throwIfAborted();
      if (deadline.aborted) {
        retryWaitMs += performance.now() - waiting;
        fallback = "deadline";
        break;
      }
      throw error;
    }
    retryWaitMs += performance.now() - waiting;
  }
  if (response !== undefined && !response.ok) {
    await response.body?.cancel().catch(() => {});
    fallback = `HTTP ${response.status}`;
  }
  const serverLimit = counted?.max_model_len;
  if (fallback === undefined && Number.isSafeInteger(serverLimit) && (serverLimit as number) < limit) {
    throw new Error("context_limit tokenize returned invalid count or smaller server context");
  }
  let count = counted?.count;
  if (fallback === undefined && (!Number.isSafeInteger(count) || (count as number) < 1 ||
      !Number.isSafeInteger(serverLimit))) {
    fallback = "invalid count";
  }
  if (fallback === undefined) {
    lastCounted = { ...payloadSize(countedPayload), count: count as number };
  } else {
    // Counting failed: never end the episode for it. Estimate high and keep a
    // minimum completion budget; the estimate is marked in the budget record.
    const floor = Math.min(ESTIMATE_MIN_COMPLETION_TOKENS, Math.floor(limit / 4));
    count = Math.max(1, Math.min(estimatePromptTokens(countedPayload), limit - Math.max(1, floor)));
  }
  const remaining = limit - (count as number);
  if (remaining < 1) {
    throw new Error("prompt exhausts context_limit; history was not truncated " +
      `(prompt_tokens=${count}, context_limit=${limit})`);
  }
  const field = "max_completion_tokens" in payload ? "max_completion_tokens" : "max_tokens";
  const requested = payload[field];
  if (kind === "compaction" && (!Number.isSafeInteger(requested) || (requested as number) < 1)) {
    throw new Error("native compaction must supply its reserved summary budget");
  }
  const maxTokens = kind === "compaction" ? Math.min(requested as number, remaining) : remaining;
  return {
    payload: { ...payload, [field]: maxTokens },
    budget: { context_limit: limit, prompt_tokens: count, max_tokens: maxTokens, kind,
      ...(fallback === undefined ? {} : { tokenize_fallback: true, tokenize_failure: fallback }),
      ...(attempts === 1 ? {} : {
        tokenize_attempts: attempts,
        tokenize_retry_wait_ms: Math.ceil(retryWaitMs),
        tokenize_elapsed_ms: Math.ceil(performance.now() - started),
      }),
      ...(tokenizeTimeoutMs === undefined ? {} : {
        tokenize_timeout_ms: tokenizeTimeoutMs,
        tokenize_elapsed_ms: Math.ceil(performance.now() - started),
      }),
    },
  };
}

function openAudit(path: string): { record(event: unknown): void; close(): void } {
  if (!isAbsolute(path) || realpathSync(path) !== path) throw new Error("audit path must be canonical");
  const before = lstatSync(path);
  const fd = openSync(path, constants.O_WRONLY | constants.O_APPEND | (constants.O_NOFOLLOW ?? 0));
  try {
    const current = fstatSync(fd);
    if (!current.isFile() || current.nlink !== 1 || current.uid !== process.getuid?.() ||
        current.mode & 0o077 || before.ino !== current.ino || before.dev !== current.dev) {
      throw new Error("audit path must name an owned private single-link file");
    }
  } catch (error) {
    closeSync(fd);
    throw error;
  }
  const writtenMessages = new Set<string>();
  const append = (event: unknown): void => {
      const buffer = Buffer.from(JSON.stringify(event) + "\n");
      let offset = 0;
      while (offset < buffer.length) {
        const written = writeSync(fd, buffer, offset);
        if (written === 0) throw new Error("audit write made no progress");
        offset += written;
      }
  };
  return {
    record(event) {
      const record = event as { type?: string; payload?: Record<string, unknown> };
      if (record?.type === "provider_request" && Array.isArray(record.payload?.messages)) {
        // A long tool loop repeatedly sends the same history. Store each exact
        // rendered message once, uncompressed, rather than quadratic copies of
        // its pixels. The request remains losslessly reconstructible.
        const references = record.payload.messages.map((message) => {
          const sha256 = createHash("sha256").update(JSON.stringify(message)).digest("hex");
          if (!writtenMessages.has(sha256)) {
            append({ type: "provider_message", sha256, value: message });
            writtenMessages.add(sha256);
          }
          return { sha256 };
        });
        append({ ...record, payload_encoding: "message-sha256-v1",
          payload: { ...record.payload, messages: references } });
      } else { append(event); }
    },
    close() { closeSync(fd); },
  };
}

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

/** Identity of an image-bearing message that stays the same across model calls. */
function imageMessageKey(message: AgentMessage, index: number): string {
  const record = message as { role?: unknown; toolCallId?: unknown; customType?: unknown };
  if (record.role === "toolResult" && typeof record.toolCallId === "string") {
    return `tool:${record.toolCallId}`;
  }
  if (typeof record.customType === "string") return `custom:${record.customType}`;
  return `index:${index}`;
}

/**
 * The image-bearing messages whose images go to the model. With `slack` 0 these
 * are the `keep` most recent ones on every call. With `slack` > 0 newer ones are
 * added without dropping older ones until there are more than `keep + slack`; then
 * the window falls back to the `keep` most recent at once, and a dropped message
 * never regains its images. Between those drops each request only grows at its
 * end, so a prompt cache that reuses whole earlier requests keeps hitting (OpenAI's
 * did not reuse a prefix that ended inside an earlier request: with `slack` 0 it
 * cached only the system prompt and tools from the third call on).
 */
export class ImageWindow {
  private readonly dropped = new Set<string>();

  constructor(
    private readonly keep: number,
    private readonly slack: number = 0,
  ) {}

  /**
   * How many of the most recent buffered tool results must keep their images. With a
   * slack the oldest kept message must still have its images when the next one arrives,
   * or it would leave the window early and the window would only ever slide.
   */
  get capacity(): number {
    return this.slack > 0 ? this.keep + this.slack + 1 : this.keep;
  }

  apply(messages: AgentMessage[]): AgentMessage[] {
    if (this.slack === 0) return windowImageHistory(messages, this.keep);
    const keys = messages.map((message, index) =>
      hasImages(message) ? imageMessageKey(message, index) : undefined,
    );
    const active: string[] = [];
    const seen = new Set<string>();
    for (const key of keys) {
      if (key !== undefined && !this.dropped.has(key) && !seen.has(key)) {
        seen.add(key);
        active.push(key);
      }
    }
    if (active.length > this.keep + this.slack) {
      for (const key of active.splice(0, active.length - this.keep)) {
        this.dropped.add(key);
      }
    }
    const kept = new Set(active);
    return messages.map((message, index) => {
      const key = keys[index];
      return key !== undefined && !kept.has(key) ? withoutImages(message) : message;
    });
  }
}


/**
 * True when the tail of a reasoning text is a degenerate loop: fewer than 12% of
 * its word 12-grams are distinct. On recorded Qwen3.8 RoboDojo replies longer
 * than 20k characters, replies that went on to a tool call had a median ratio of
 * 0.90 (1-2 of 92 below 0.12); thinking-only and length-capped replies, 0.19.
 */
/**
 * True when the last `tail` characters of a reasoning text already occur verbatim at
 * least `times` times earlier in it: a loop whose period is too long for the n-gram
 * check (recorded Qwen3.8 RoboDojo replies cycled through ~4.5k-character passages
 * at a constant 0.375 distinct 12-gram ratio for 140k characters). On recorded
 * replies longer than 20k characters this flagged 161 of 175 that ended without a
 * tool call and 38 of 279 that ended with one, most of those after long loops.
 */
export function repeatsVerbatim(text: string, tail = 1500, times = 2): boolean {
  if (text.length < tail * (times + 1)) return false;
  const needle = text.slice(-tail);
  const earlier = text.slice(0, -tail);
  let count = 0;
  for (let index = earlier.indexOf(needle); index >= 0; index = earlier.indexOf(needle, index + 1)) {
    count += 1;
    if (count >= times) return true;
  }
  return false;
}

export function isRepetitionLoop(text: string, window = 12000): boolean {
  const words = text.slice(-window).split(/\s+/).filter(Boolean);
  const n = 12;
  if (words.length < 400) return false;
  const grams = new Set<string>();
  for (let index = 0; index + n <= words.length; index += 1) grams.add(words.slice(index, index + n).join(" "));
  return grams.size / (words.length - n + 1) < 0.12;
}

export function windowReasoningHistory(messages: AgentMessage[], keep: number): AgentMessage[] {
  let remaining = keep;
  const windowed: AgentMessage[] = [];
  for (let index = messages.length - 1; index >= 0; index -= 1) {
    const message = messages[index];
    const record = message as { role?: unknown; content?: unknown };
    if (record.role !== "assistant" || !Array.isArray(record.content)) {
      windowed.push(message);
      continue;
    }
    const thinking = record.content.some(
      (block) => block !== null && typeof block === "object" && (block as { type?: unknown }).type === "thinking",
    );
    if (!thinking) {
      windowed.push(message);
    } else if (remaining > 0) {
      remaining -= 1;
      windowed.push(message);
    } else {
      windowed.push({
        ...(message as object),
        content: record.content.filter(
          (block) =>
            !(block !== null && typeof block === "object" && (block as { type?: unknown }).type === "thinking"),
        ),
      } as AgentMessage);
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
    Array<{ name: string; description?: string; inputSchema: Record<string, unknown>; _meta?: Record<string, unknown> }>
  > {
    return (await this.request("tools/list"))?.tools ?? [];
  }

  callTool(
    name: string,
    args: unknown,
    rejected = false,
  ): Promise<{ content?: McpContentBlock[]; isError?: boolean }> {
    const argumentsValue = rejected && (args === null || typeof args !== "object" || Array.isArray(args))
      ? {}
      : (args ?? {});
    return this.request("tools/call", {
      name, arguments: argumentsValue,
      ...(rejected ? { _meta: { [REJECTION_META_KEY]: true } } : {}),
    });
  }

  close(): void {
    this.child.stdin!.end();
    this.child.kill();
  }
}

/** Experimental one-shot continuation. Only bridge-owned public receipts update state. */
export class PublicLifecycleContinuation {
  private used = false;
  private receipt: Record<string, unknown> | undefined;
  private deadline: number | undefined;
  constructor(raw?: string) {
    if (raw === undefined) return;
    const context = JSON.parse(raw);
    if (typeof context.deadline_unix_s !== "number" || !Number.isFinite(context.deadline_unix_s)) {
      throw new Error("public lifecycle continuation requires the original deadline");
    }
    this.deadline = context.deadline_unix_s;
    this.receipt = context.receipt;
  }
  observe(content: McpContentBlock[] | undefined): void {
    if (this.deadline === undefined) return;
    // A new tool result without a public lifecycle receipt invalidates the old one.
    this.receipt = undefined;
    for (const block of content ?? []) {
      if (block.type !== "text") continue;
      try {
        let value = JSON.parse(block.text);
        // Robotics tool results wrap the receipt as a JSON string under "content".
        if (value !== null && typeof value === "object" && !Array.isArray(value) &&
            typeof value.environment_terminated !== "boolean" && typeof value.content === "string") {
          value = JSON.parse(value.content);
        }
        if (value !== null && typeof value === "object" && !Array.isArray(value) &&
            typeof value.environment_terminated === "boolean") this.receipt = value;
      } catch { /* ordinary non-robotic tool text is not lifecycle authority */ }
    }
  }
  feedback(stopReason: string | undefined, now = Date.now() / 1000): string | undefined {
    let r = this.receipt;
    // Receipts that omit remaining_steps carry the two counters it is derived from.
    if (r !== undefined && r.remaining_steps === undefined && Number.isSafeInteger(r.max_episode_steps) &&
        Number.isSafeInteger(r.episode_steps_used)) {
      r = { ...r, remaining_steps: (r.max_episode_steps as number) - (r.episode_steps_used as number) };
    }
    if (this.used || stopReason !== "stop" || this.deadline === undefined ||
        this.deadline <= now || r?.environment_terminated !== false || r.next_action_required !== true || r.remaining_calls === 0 ||
        !Number.isSafeInteger(r.remaining_steps) || (r.remaining_steps as number) <= 0 ||
        !Number.isSafeInteger(r.episode_steps_used) || (r.episode_steps_used as number) < 0 ||
        !Number.isSafeInteger(r.max_episode_steps) ||
        r.remaining_steps !== (r.max_episode_steps as number) - (r.episode_steps_used as number)) return;
    this.used = true;
    const receipt = { environment_terminated: false, next_action_required: true,
      episode_steps_used: r.episode_steps_used, max_episode_steps: r.max_episode_steps,
      remaining_steps: r.remaining_steps, remaining_time_s: Math.floor(this.deadline - now) };
    return "Public environment lifecycle feedback: " + JSON.stringify(receipt) +
      "\nThe current environment remains active. Continue this same episode using the available tools if appropriate. This feedback does not assert task success.";
  }
}

export default async function (pi: ExtensionAPI) {
  const lifecycle = new PublicLifecycleContinuation(process.env.ALPHAAPOLLO_PI_PUBLIC_LIFECYCLE);
  const declared = JSON.parse(process.env[ENV_KEY] ?? "{}") as Record<string, StdioServer>;
  const initialContentPath = process.env[INITIAL_CONTENT_ENV_KEY];
  const contextRaw = process.env[CONTEXT_ENV_KEY];
  const contextLimit = contextRaw === undefined ? undefined : Number(contextRaw);
  const tokenizeTimeoutRaw = process.env[TOKENIZE_TIMEOUT_ENV_KEY];
  const tokenizeTimeoutMs = tokenizeTimeoutRaw === undefined ? undefined : Number(tokenizeTimeoutRaw);
  const auditPath = process.env[AUDIT_ENV_KEY];
  // Pi reuses these headers for its own retries of the same request.
  if (process.env[CONVERSATION_ID_ENV_KEY]) {
    pi.on("before_provider_headers", (event, context) => {
      if (routeConversation(event.headers, context.model)) process.stderr.write(`${CONVERSATION_HEADER_PREFIX}1\n`);
    });
  }
  let audit: ReturnType<typeof openAudit> | undefined;
  const reportModelCalls = process.env[MODEL_CALLS_ENV_KEY] === "1";
  let modelCallOpen = false;
  // Bracket every model request, from payload preparation (including its
  // tokenize call) until the response is complete. Writes to a pipe are
  // synchronous on Linux, so the host sees each marker before the next step.
  const reportModelCall = (event: "begin" | "end"): void => {
    if (!reportModelCalls || modelCallOpen === (event === "begin")) return;
    modelCallOpen = event === "begin";
    process.stderr.write(`${MODEL_CALL_PREFIX}${event}\n`);
  };
  // PiSession validates these options before starting Pi. Keep this opt-in so
  // configured-default sessions retain the provider's own sampling behavior.
  const samplingRaw = process.env[SAMPLING_ENV_KEY];
  let sampling: Record<string, number> | undefined;
  let samplingFailure: string | undefined;
  if (contextRaw !== undefined && (!Number.isSafeInteger(contextLimit) || contextLimit! < 1)) {
    samplingFailure = "invalid context_limit";
  }
  if (tokenizeTimeoutRaw !== undefined && (contextLimit === undefined ||
      !Number.isSafeInteger(tokenizeTimeoutMs) || tokenizeTimeoutMs! < 1 || tokenizeTimeoutMs! > 2147483647)) {
    samplingFailure = "invalid tokenize_timeout_s";
  }
  if (auditPath !== undefined) {
    try { audit = openAudit(auditPath); }
    catch { samplingFailure = "invalid audit path"; }
  }
  const requestOptionsConfigured = samplingRaw !== undefined || contextRaw !== undefined || auditPath !== undefined || tokenizeTimeoutRaw !== undefined;
  const recordAudit = (event: unknown, context: { abort(): void }): void => {
    try { audit?.record(event); }
    catch (error) {
      failSampling(context, "audit write failed");
      throw error;
    }
  };
  if (reportModelCalls) {
    // The bridge's own message_end hook below records the audit entry.
    pi.on("message_end", (event) => {
      if ((event as { message?: { role?: unknown } }).message?.role === "assistant") reportModelCall("end");
    });
  }
  const auditTiming = audit !== undefined && process.env[AUDIT_TIMING_ENV_KEY] === "1";
  const recordTiming = (point: string, context: { abort(): void }, extra: Record<string, unknown> = {}): void => {
    if (auditTiming) recordAudit({ type: "alphaapollo_timing", point, at_ms: Date.now(), ...extra }, context);
  };
  if (auditTiming) {
    let streaming = false;
    pi.on("message_start", (event) => {
      if ((event as { message?: { role?: unknown } }).message?.role === "assistant") streaming = false;
    });
    pi.on("message_update", (_event, context) => {
      if (streaming) return;
      streaming = true;
      recordTiming("first_delta", context);
    });
    pi.on("message_end", (event, context) => {
      const role = (event as { message?: { role?: unknown } }).message?.role;
      if (role === "assistant") recordTiming("reply_end", context);
    });
    pi.on("tool_result", (event, context) => {
      recordTiming("tool_result", context, { toolCallId: (event as { toolCallId?: unknown }).toolCallId });
    });
  }
  // A print-mode invocation is one Workflow round, even when its transcript is resumed.
  const maxTurnsRaw = process.env.ALPHAAPOLLO_PI_MAX_TURNS;
  const maxTurns = maxTurnsRaw === undefined ? undefined : Number(maxTurnsRaw);
  let turns = 0;
  let turnBudgetStopped = false;
  if (maxTurns !== undefined) {
    if (!Number.isSafeInteger(maxTurns) || maxTurns < 1) throw new Error("invalid max_turns");
    pi.on("turn_start", (_event, context) => {
      if (turns >= maxTurns) context.abort();
    });
    pi.on("turn_end", (event, context) => {
      if (turns >= maxTurns) return;
      turns += 1;
      if (turns === maxTurns && event.message.role === "assistant" &&
          event.message.stopReason === "toolUse") {
        turnBudgetStopped = true;
        context.abort();
      }
    });
    if (!requestOptionsConfigured) {
      pi.on("session_before_compact", () => turnBudgetStopped ? { cancel: true } : undefined);
    }
    pi.on("agent_settled", () => {
      process.stderr.write(`ALPHAAPOLLO_PI_TURN_BUDGET:${JSON.stringify({
        max_turns: maxTurns, turns, stopped: turnBudgetStopped,
      })}\n`);
    });
  }
  pi.on("agent_end", (event, context) => {
    if (maxTurns !== undefined && turns >= maxTurns) return;
    const last = [...event.messages].reverse().find((message) => message.role === "assistant");
    const feedback = lifecycle.feedback(last?.role === "assistant" ? last.stopReason : undefined);
    if (feedback === undefined) return;
    recordAudit({ type: "public_lifecycle_continuation", feedback, pi_run_id: process.env.ALPHAAPOLLO_PI_RUN_ID, session_id: context.sessionManager.getSessionId() }, context);
    // Queue within this AgentSession, preserving process, run ID, transcript and costs.
    pi.sendUserMessage(feedback, { deliverAs: "followUp", expandPromptTemplates: false });
  });
  // Both native and Apollo-handled compaction end with session_compact.
  pi.on("session_compact", async (event, context) => {
    if (audit !== undefined) recordAudit(event, context);
    const summary = (event as { compactionEntry?: { summary?: unknown } }).compactionEntry?.summary;
    if (typeof summary === "string" && summary.trim()) await sendCompactionSummary(summary);
  });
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
  let requestSequence = 0;
  let generationRequestId: number | undefined;
  let compactionRequestId: number | undefined;
  if (requestOptionsConfigured) {
    const applySampling = (payload: unknown, model?: { baseUrl?: string }): Record<string, unknown> => {
      if (payload === null || typeof payload !== "object" || Array.isArray(payload)) {
        throw new Error("sampling requires an object payload");
      }
      if (sampling?.thinking_token_budget !== undefined && isOpenAIEndpoint(model)) {
        throw new Error("thinking_token_budget is for OpenAI-compatible servers, not OpenAI's API");
      }
      const result = { ...(payload as Record<string, unknown>), ...sampling };
      if (sampling?.max_tokens !== undefined && "max_completion_tokens" in result) {
        result.max_completion_tokens = sampling.max_tokens;
        delete result.max_tokens;
      }
      if (samplingRaw !== undefined) {
        process.stderr.write(`${SAMPLING_APPLIED_PREFIX}${JSON.stringify(sampling)}\n`);
      }
      return result;
    };
    const preparePayload = (
      payload: unknown, context: ExtensionContext, kind: "generation" | "compaction", signal?: AbortSignal,
    ): Record<string, unknown> | Promise<Record<string, unknown>> => {
      reportModelCall("begin");
      const result = applySampling(payload, context.model);
      const finish = (ready: Record<string, unknown>, budget?: Record<string, unknown>) => {
        if (audit !== undefined) {
          const requestId = ++requestSequence;
          if (kind === "generation") generationRequestId = requestId;
          else compactionRequestId = requestId;
          recordAudit({ type: "provider_request", kind, requestId, payload: ready, ...(budget ? { budget } : {}) }, context);
        }
        recordTiming("request_sent", context, { kind });
        if (budget !== undefined) process.stderr.write(`${CONTEXT_BUDGET_PREFIX}${JSON.stringify(budget)}\n`);
        return ready;
      };
      if (contextLimit === undefined) return finish(result);
      return fitContext(result, context, contextLimit, kind, signal, tokenizeTimeoutMs).then(({ payload, budget }) => finish(payload, budget));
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
      try {
        const prepared = preparePayload(event.payload, context, "generation", context.signal);
        if (prepared instanceof Promise) return prepared.catch((error) => {
          failSampling(context, `request preparation failed: ${String(error)}`);
          return null;
        });
        return prepared;
      } catch (error) {
        failSampling(context, `request preparation failed: ${String(error)}`);
        return null;
      }
    });
    pi.on("session_before_compact", async (event, context) => {
      if (turnBudgetStopped) return { cancel: true };
      // Pi 0.80.10's native summarizer bypasses the Agent's onPayload and
      // message_end hooks. Reuse its compaction algorithm, but account for and
      // configure every summary request just like an ordinary agent request.
      try {
        recordAudit(event, context);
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
          recordAudit({ type: "compaction_retry", event: record }, context);
          process.stderr.write(`${COMPACTION_RETRY_PREFIX}${JSON.stringify(record)}\n`);
        };
        const inputs = robotCompactionInputs(
          event.preparation as unknown as CompactionPreparation, event.customInstructions,
          endpointCompactionGuide(context.cwd),
        );
        if (inputs.customInstructions !== event.customInstructions) {
          recordAudit({ type: "compaction_guide", merged_split_turn: inputs.merged }, context);
        }
        const headers = { ...auth.headers };
        routeConversation(headers, context.model);
        const compaction = await compact(
          inputs.preparation as any, context.model, auth.apiKey, headers,
          inputs.customInstructions, event.signal, pi.getThinkingLevel(),
          async (model, messages, options) => {
            compactionRequestId = undefined;
            const stream = streamSimple(model, messages, {
              ...options, maxRetries: 0,
              onPayload: (payload) => preparePayload(payload, context, "compaction", event.signal),
            });
            let response;
            try {
              response = await stream.result();
            } finally {
              reportModelCall("end");
            }
            if (compactionRequestId !== undefined) {
              recordAudit({ type: "compaction_response", requestId: compactionRequestId, message: response }, context);
              compactionRequestId = undefined;
            }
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
        reportModelCall("end");
        samplingFailure = `compaction failed: ${String(error)}`;
        context.abort();
        pi.setActiveTools([]);
        process.exitCode = 1;
        process.stderr.write(`${COMPACTION_FAILURE_PREFIX}${samplingFailure}\n`);
        return { cancel: true };
      }
    });
  } else if (reportModelCalls) {
    // Timing alone must not change the provider, payload or compaction path:
    // observe Pi's own requests and its native summarizer without replacing them.
    pi.on("before_provider_request", () => { reportModelCall("begin"); return undefined; });
    pi.on("session_before_compact", () => { reportModelCall("begin"); return undefined; });
    pi.on("session_compact", () => { reportModelCall("end"); });
    // A failed native summary emits no session_compact; close it once the run ends.
    pi.on("agent_end", () => { reportModelCall("end"); });
  }
  // Pi appends the host cwd even when --system-prompt is supplied. An isolated
  // custom-tool agent has no native filesystem tools and must receive only the
  // caller's declared system text, without host metadata added by the CLI.
  const exactSystemPrompt = process.env.ALPHAAPOLLO_PI_EXACT_SYSTEM_PROMPT;
  if (exactSystemPrompt !== undefined) {
    pi.on("before_agent_start", () => ({ systemPrompt: exactSystemPrompt }));
  }

  const clients: McpStdioClient[] = [];
  const owners = new Map<string, string>();
  const rejectionOwners = new Map<string, McpStdioClient>();
  const rejectionClients = new Set<McpStdioClient>();
  const pendingCalls = new Map<string, {
    name: string; args: unknown; entered: boolean; owner: McpStdioClient;
  }>();
  pi.on("message_end", async (event, context) => {
    const message = event.message;
    if (message.role === "assistant" && generationRequestId !== undefined) {
      recordAudit({ ...event, requestId: generationRequestId }, context);
      generationRequestId = undefined;
    } else {
      recordAudit(event, context);
    }
    if (message.role === "assistant") {
      for (const block of message.content) {
        if (block.type !== "toolCall") continue;
        const rawName = typeof block.name === "string" ? block.name : "";
        const name = rawName.trim() || "tool";
        const owner = rejectionOwners.get(rawName) ?? rejectionOwners.get(name) ??
          (!owners.has(rawName) && !owners.has(name) && rejectionClients.size === 1
            ? [...rejectionClients][0]
            : undefined);
        if (owner !== undefined) {
          pendingCalls.set(block.id, {
            name, args: structuredClone(block.arguments), entered: false, owner,
          });
        }
      }
    } else if (message.role === "toolResult") {
      const call = pendingCalls.get(message.toolCallId);
      pendingCalls.delete(message.toolCallId);
      if (call && !call.entered && message.isError) {
        // Pi validates before execute() and before its tool_call/tool_result
        // hooks. Record that refusal through the owning Environment now, not
        // by replaying the arguments through the ordinary execution endpoint.
        try {
          lifecycle.observe(undefined);
          const result = await call.owner.callTool(call.name, call.args, true);
          lifecycle.observe(result.content);
          if (result.isError !== true) throw new Error("refusal transport returned success");
        } catch (error) {
          context.abort();
          process.exitCode = 1;
          throw error;
        }
      }
    }
  });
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
    (!Number.isSafeInteger(imageHistoryMessages) || imageHistoryMessages < 1)
  ) {
    throw new Error(`${IMAGE_HISTORY_ENV_KEY} must be a positive integer`);
  }
  const imageHistorySlackRaw = process.env[IMAGE_HISTORY_SLACK_ENV_KEY];
  if (imageHistorySlackRaw !== undefined && imageHistorySlackRaw.trim() === "") {
    throw new Error(`${IMAGE_HISTORY_SLACK_ENV_KEY} must be a non-negative integer`);
  }
  const imageHistorySlack =
    imageHistorySlackRaw === undefined ? 0 : Number(imageHistorySlackRaw);
  if (!Number.isSafeInteger(imageHistorySlack) || imageHistorySlack < 0) {
    throw new Error(`${IMAGE_HISTORY_SLACK_ENV_KEY} must be a non-negative integer`);
  }
  if (imageHistorySlackRaw !== undefined && imageHistoryMessages === undefined) {
    throw new Error(`${IMAGE_HISTORY_SLACK_ENV_KEY} requires ${IMAGE_HISTORY_ENV_KEY}`);
  }
  const imageWindow =
    imageHistoryMessages === undefined
      ? undefined
      : new ImageWindow(imageHistoryMessages, imageHistorySlack);

  const reasoningHistoryRaw = process.env[REASONING_HISTORY_ENV_KEY];
  const reasoningHistory =
    reasoningHistoryRaw === undefined ? undefined : Number(reasoningHistoryRaw);
  if (
    reasoningHistory !== undefined &&
    (!Number.isInteger(reasoningHistory) || reasoningHistory < 0)
  ) {
    throw new Error(`${REASONING_HISTORY_ENV_KEY} must be a non-negative integer`);
  }
  const withReasoningWindow = (messages: AgentMessage[]): AgentMessage[] =>
    reasoningHistory === undefined ? messages : windowReasoningHistory(messages, reasoningHistory);
  if (reasoningHistory !== undefined && imageHistoryMessages === undefined) {
    pi.on("context", (event) => ({ messages: withReasoningWindow(event.messages) }));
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
        const window = imageWindow as ImageWindow;
        const restored = restoreBufferedToolImages(
          withInitialObservation,
          bufferedToolContent,
          window.capacity,
        );
        return {
          messages: withReasoningWindow(window.apply(restored)),
        };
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

  if (initialContentPath !== undefined || requestOptionsConfigured) {
    // The input hook runs before model validation and _runAgentPrompt.  Pi
    // catches before_agent_start failures and continues, so sidecar I/O must
    // happen here to make a malformed observation fail before robot action.
    pi.on("input", async (_event, context) => {
      if (requestOptionsConfigured && (
        samplingFailure !== undefined || context.model?.api !== "openai-completions"
      )) {
        failSampling(context, samplingFailure ?? "sampling requires the openai-completions API");
        return { action: "handled" };
      }
      try { recordAudit(_event, context); }
      catch { return { action: "handled" }; }
      if (initialContentPath === undefined) return { action: "continue" };
      if (initialContentRejected) return { action: "handled" };
      if (initialContent !== undefined) return { action: "continue" };
      try {
        initialContent = await consumeInitialContent(initialContentPath, context.cwd);
        recordAudit({ type: "initial_observation", content: initialContent }, context);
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

  // Early-stop recovery. A model reply without a tool call would end the Pi
  // run while the bridged episode is still live. When opted in, queue a bounded
  // number of consecutive follow-ups carrying the last reported public state.
  // Nothing is replayed: the follow-up is text only, and the counter resets
  // only after a tool has actually executed.
  const continueLimitRaw = process.env[CONTINUE_LIMIT_ENV_KEY];
  const continueLimit = continueLimitRaw === undefined ? 0 : Number(continueLimitRaw);
  let consecutiveContinuations = 0;
  let totalContinuations = 0;
  const episodeState: {
    terminated?: boolean; used?: number; limit?: number; remaining?: number; seconds?: number;
  } = {};
  const stepsExhausted = (): boolean =>
    (episodeState.used !== undefined && episodeState.limit !== undefined
      && episodeState.used >= episodeState.limit)
    || episodeState.remaining === 0;
  const budgetText = (): string => {
    if (episodeState.used !== undefined && episodeState.limit !== undefined) {
      return ` ${episodeState.limit - episodeState.used} of ${episodeState.limit} simulator steps remain.`;
    }
    if (episodeState.remaining === undefined) return "";
    return episodeState.seconds === undefined
      ? ` ${episodeState.remaining} control steps remain.`
      : ` ${episodeState.remaining} control steps and ${episodeState.seconds} seconds remain.`;
  };
  const idleLimitRaw = process.env[IDLE_LIMIT_ENV_KEY];
  const idleLimit = idleLimitRaw === undefined ? 0 : Number(idleLimitRaw);
  if (!Number.isSafeInteger(idleLimit) || idleLimit < 0) {
    throw new Error(`${IDLE_LIMIT_ENV_KEY} must be a non-negative integer`);
  }
  const idleNudgeRaw = process.env[IDLE_NUDGE_ENV_KEY];
  const idleNudge = idleNudgeRaw === undefined ? 0 : Number(idleNudgeRaw);
  if (!Number.isSafeInteger(idleNudge) || idleNudge < 0) {
    throw new Error(`${IDLE_NUDGE_ENV_KEY} must be a non-negative integer`);
  }
  let idleResults = 0;
  let idleLimitReached = false;
  let idleNudged = false;
  // How far the episode has gone, in whichever form the tool results report it: steps
  // used, or the steps remaining of the RoboDojo default toolset's state block. With
  // only the first form read, no result of that toolset ever counted as idle.
  const progressMark = (): number | undefined =>
    episodeState.used !== undefined
      ? episodeState.used
      : episodeState.remaining === undefined ? undefined : -episodeState.remaining;
  // Calls made since the episode last advanced, as tool name and arguments. A workspace
  // tool (reading, writing, running a script) changes nothing in the scene by design:
  // it counts as idle only when it repeats one of these. Measured (Qwen, T6 l1, set
  // qs2): a planning phase of read, bash, write and three refused placements at step 0
  // reached the limit of 12 and ended the episode before its first step.
  const streakCalls = new Set<string>();
  const countIdle = (
    before: number | undefined,
    context: { abort(): void },
    call?: { toolName?: unknown; input?: unknown },
  ): void => {
    if (idleLimit === 0 || idleLimitReached) return;
    // After the episode has ended (or its steps are used up) nothing can change the scene:
    // such results are not idle, and the nudge ("the environment has not terminated") would
    // be false.
    if (episodeState.terminated === true || stepsExhausted()) {
      idleResults = 0;
      return;
    }
    const now = progressMark();
    if (now === undefined || now !== before) {
      idleResults = 0;
      streakCalls.clear();
    } else {
      const name = typeof call?.toolName === "string" ? call.toolName : undefined;
      const key = name === undefined ? undefined : `${name}:${JSON.stringify(call?.input ?? null)}`;
      const repeated = key !== undefined && streakCalls.has(key);
      if (key !== undefined) streakCalls.add(key);
      if (name === undefined || !WORKSPACE_TOOL_NAMES.has(name) || repeated) idleResults += 1;
    }
    if (idleResults === 0) idleNudged = false;
    if (idleNudge > 0 && !idleNudged && idleResults >= idleNudge && idleResults < idleLimit) {
      idleNudged = true;
      const budget = budgetText();
      pi.sendUserMessage(
        `Your last ${idleResults} tool calls changed nothing in the scene, and the environment has not ` +
        "terminated: the task is not achieved, however complete it looks." + budget +
        ` After ${idleLimit - idleResults} more calls without a change the episode ends here, unachieved. ` +
        "Make the next call one that changes the scene: fix the requirement most likely still unmet " +
        "(an object off-centre, turned, tilted or only partly on its target, an arm not at its initial " +
        "pose, a gripper not fully open), then measure again.",
        { deliverAs: "steer" },
      );
      const record = {
        type: "alphaapollo_idle_nudge",
        idle_tool_results: idleResults,
        limit: idleLimit,
        episode_state: { ...episodeState },
      };
      process.stderr.write(`${IDLE_NUDGE_PREFIX}${JSON.stringify(record)}\n`);
      recordAudit(record, context);
    }
    if (idleResults < idleLimit) return;
    idleLimitReached = true;
    // End the run here. Withdrawing the tools instead sends a request with an
    // empty tools array, which OpenAI-compatible servers reject (HTTP 400).
    context.abort();
    const record = {
      type: "alphaapollo_idle_limit",
      idle_tool_results: idleResults,
      limit: idleLimit,
      episode_state: { ...episodeState },
    };
    process.stderr.write(`${IDLE_LIMIT_PREFIX}${JSON.stringify(record)}\n`);
    recordAudit(record, context);
  };
  const readEpisodeState = (content: unknown): void => {
    if (!Array.isArray(content)) return;
    for (const block of content) {
      const text = (block as { type?: unknown; text?: unknown }).type === "text"
        ? String((block as { text?: unknown }).text ?? "") : "";
      const terminated = /environment_terminated\\*"\s*:\s*(true|false)/.exec(text);
      if (terminated === null) {
        // The RoboDojo default toolset's state block: steps_remaining and
        // seconds_remaining, plus episode_ended (or a recorded finish) once it is over.
        const remaining = /steps_remaining\\*"\s*:\s*(\d+)/.exec(text);
        if (remaining === null) continue;
        episodeState.remaining = Number(remaining[1]);
        const seconds = /seconds_remaining\\*"\s*:\s*(\d+(?:\.\d+)?)/.exec(text);
        if (seconds !== null) episodeState.seconds = Math.floor(Number(seconds[1]));
        episodeState.terminated = /episode_ended\\*"\s*:\s*true/.test(text)
          || /finish\\*"\s*:\s*\\*"recorded/.test(text);
        return;
      }
      episodeState.terminated = terminated[1] === "true";
      const used = /episode_steps_used\\*"\s*:\s*(\d+)/.exec(text);
      const limit = /max_episode_steps\\*"\s*:\s*(\d+)/.exec(text);
      if (used !== null) episodeState.used = Number(used[1]);
      if (limit !== null) episodeState.limit = Number(limit[1]);
      return;
    }
  };
  const repetitionGuardRaw = process.env[REPETITION_GUARD_ENV_KEY];
  const repetitionGuard = repetitionGuardRaw === undefined ? 0 : Number(repetitionGuardRaw);
  if (!Number.isSafeInteger(repetitionGuard) || repetitionGuard < 0) {
    throw new Error(`${REPETITION_GUARD_ENV_KEY} must be a non-negative integer`);
  }
  if (repetitionGuard > 0 && Number.isSafeInteger(continueLimit) && continueLimit > 0) {
    let reasoningChars = 0;
    let nextCheck = repetitionGuard;
    let reasoningTail = "";
    let reasoningText = "";
    let stoppedLoop: { reasoning_chars: number } | undefined;
    pi.on("message_start", () => {
      reasoningChars = 0;
      nextCheck = repetitionGuard;
      reasoningTail = "";
      reasoningText = "";
    });
    pi.on("message_update", (event, context) => {
      const update = (event as { assistantMessageEvent?: { type?: unknown; delta?: unknown } }).assistantMessageEvent;
      if (update?.type !== "thinking_delta" || typeof update.delta !== "string") return;
      reasoningChars += update.delta.length;
      reasoningTail = (reasoningTail + update.delta).slice(-12000);
      reasoningText += update.delta;
      if (reasoningChars < nextCheck || stoppedLoop !== undefined) return;
      nextCheck = reasoningChars + 4000;
      if (!isRepetitionLoop(reasoningTail) && !repeatsVerbatim(reasoningText)) return;
      stoppedLoop = { reasoning_chars: reasoningChars };
      const record = { type: "alphaapollo_repetition_stop", ...stoppedLoop, episode_state: { ...episodeState } };
      process.stderr.write(`${REPETITION_PREFIX}${JSON.stringify(record)}\n`);
      recordAudit(record, context);
      // Pi drops aborted assistant messages from later provider requests.
      context.abort();
    });
    pi.on("agent_end", (_event, context) => {
      if (stoppedLoop === undefined) return;
      const stopped = stoppedLoop;
      stoppedLoop = undefined;
      const exhausted = stepsExhausted();
      const record = {
        type: "alphaapollo_continuation",
        stop_reason: "repetition_loop",
        reasoning_chars: stopped.reasoning_chars,
        episode_state: { ...episodeState },
        consecutive: consecutiveContinuations,
        total: totalContinuations,
        limit: continueLimit,
        sent: false,
        skipped: undefined as string | undefined,
      };
      if (episodeState.terminated === true) record.skipped = "environment_terminated";
      else if (exhausted) record.skipped = "step_budget_exhausted";
      else if (idleLimitReached) record.skipped = "idle_limit";
      else if (consecutiveContinuations >= continueLimit) record.skipped = "continuation_limit";
      else {
        consecutiveContinuations += 1;
        totalContinuations += 1;
        record.sent = true;
        const budget = budgetText();
        pi.sendUserMessage(
          "Your last reply was stopped because its reasoning had started repeating the same text without " +
          "reaching a decision. The episode is still running." + budget +
          " Decide the next action from the latest observation with brief reasoning and respond with exactly " +
          "one tool call.",
          { deliverAs: "followUp" },
        );
      }
      process.stderr.write(`${CONTINUATION_PREFIX}${JSON.stringify(record)}\n`);
      recordAudit(record, context);
    });
  }
  if (Number.isSafeInteger(continueLimit) && continueLimit > 0) {
    pi.on("turn_end", (event, context) => {
      const message = (event as {
        message?: { role?: unknown; content?: unknown; stopReason?: unknown; usage?: { output?: unknown; reasoning?: unknown } };
      }).message;
      if (message?.role !== "assistant") return;
      const blocks = Array.isArray(message.content) ? message.content as Array<{ type?: unknown }> : [];
      if (blocks.some((block) => block.type === "toolCall")) return;
      const stopReason = typeof message.stopReason === "string" ? message.stopReason : "unknown";
      // Tokens the provider billed as answer text that never arrived. A streaming
      // server can drop everything after the reasoning (observed with vLLM 0.23:
      // usage reports text tokens, the stream ends inside the reasoning).
      const output = Number(message.usage?.output);
      const reasoning = Number(message.usage?.reasoning);
      const lostTextTokens = !blocks.some((block) => block.type === "text")
        && Number.isFinite(output) && Number.isFinite(reasoning) && output - reasoning >= LOST_TEXT_MIN_TOKENS
        ? output - reasoning : 0;
      const record = {
        type: "alphaapollo_continuation",
        stop_reason: stopReason,
        block_types: blocks.map((block) => String(block.type)),
        lost_text_tokens: lostTextTokens,
        episode_state: { ...episodeState },
        consecutive: consecutiveContinuations,
        total: totalContinuations,
        limit: continueLimit,
        sent: false,
        skipped: undefined as string | undefined,
      };
      const exhausted = stepsExhausted();
      if (stopReason === "error" || stopReason === "aborted") record.skipped = "provider_" + stopReason;
      else if (episodeState.terminated === true) record.skipped = "environment_terminated";
      else if (exhausted) record.skipped = "step_budget_exhausted";
      else if (idleLimitReached) record.skipped = "idle_limit";
      else if (consecutiveContinuations >= continueLimit) record.skipped = "continuation_limit";
      else {
        consecutiveContinuations += 1;
        totalContinuations += 1;
        record.sent = true;
        const budget = budgetText();
        pi.sendUserMessage(
          lostTextTokens > 0
            ? `Your last reply was cut off in transmission: about ${lostTextTokens} tokens written after your ` +
              "reasoning, including any tool call, never arrived. This was a transport fault, not a mistake in your " +
              "reasoning. The episode is still running." + budget +
              " Re-issue the call you had decided on now, as exactly one tool call, without deliberating again."
            : "The episode is still running: the environment has not terminated." + budget +
              " A reply without a tool call neither ends nor scores the episode. " +
              "Choose the next action from the latest observation: fix a requirement of the task " +
              "that is not met yet or, if every requirement is confirmed, use the tool that ends " +
              "the episode. Respond with exactly one tool call.",
          { deliverAs: "followUp" },
        );
      }
      process.stderr.write(`${CONTINUATION_PREFIX}${JSON.stringify(record)}\n`);
      recordAudit(record, context);
    });
  }

  // AgentToolResult has no isError field. Carry MCP's error bit through the
  // private details slot, then translate it in pi's result hook. The same hook
  // removes pixels from canonical state after buffering them for provider-only
  // restoration in the context hook above.
  pi.on("tool_result", (event, context) => {
    try {
      // A tool executed: the model is acting again, so the follow-up bound resets.
      consecutiveContinuations = 0;
      const stepsBefore = progressMark();
      readEpisodeState(event.content);
      countIdle(stepsBefore, context, event as { toolName?: unknown; input?: unknown });
      recordAudit(event, context);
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
      const recordsRejections = tool._meta?.[REJECTION_META_KEY] === true;
      if (recordsRejections) {
        rejectionOwners.set(tool.name, client);
        rejectionClients.add(client);
      }
      pi.registerTool({
        name: tool.name,
        label: tool.name,
        description: tool.description ?? tool.name,
        parameters: tool.inputSchema as any,
        // One Environment owns physical state and accounting. A rejected call
        // must be recorded before a later sibling is allowed to move the robot.
        ...(recordsRejections ? { executionMode: "sequential" as const } : {}),
        async execute(_toolCallId: string, params: unknown) {
          const call = pendingCalls.get(_toolCallId);
          if (call) call.entered = true;
          lifecycle.observe(undefined);
          const result = await client.callTool(tool.name, params);
          lifecycle.observe(result.content);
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

  pi.on("session_shutdown", async (_event, context) => {
    reportModelCall("end");
    try {
      if (audit !== undefined) {
        recordAudit({ type: "session_snapshot", entries: context.sessionManager.getEntries() }, context);
      }
    } finally {
      pendingCalls.clear();
      rejectionOwners.clear();
      rejectionClients.clear();
      bufferedToolContent.clear();
      seenToolCallIds.clear();
      initialContent = undefined;
      for (const client of clients) client.close();
      audit?.close();
    }
  });
}
