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

// Prompt counting, conservative fallback and completion-budget calculation.

import type { ExtensionContext } from "@earendil-works/pi-coding-agent";
import { setTimeout as delay } from "node:timers/promises";

const TOKENIZE_RETRY_PREFIX = "ALPHAAPOLLO_PI_TOKENIZE_RETRY:";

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
