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

// Provider-request history projection and bounded, process-local image buffers.

import type { ImageContent, TextContent } from "@earendil-works/pi-ai";
import type { AgentMessage } from "@earendil-works/pi-agent-core";

export type PiContent = TextContent | ImageContent;
export type ImageIsolationFailureReason =
  | "duplicate_tool_call_id"
  | "pending_image_limit_exceeded"
  | "internal_image_isolation_error";

const IMAGE_EVIDENCE_DETAILS_KEY = "alphaapolloImageEvidence";
const IMAGE_ISOLATION_ERROR_DETAILS_KEY = "alphaapolloImageIsolationError";
const OMITTED_IMAGES_TEXT = "[earlier image content omitted]";

function messageContent(message: AgentMessage): unknown {
  if (message === null || typeof message !== "object" || !("content" in message)) {
    return undefined;
  }
  return (message as { content?: unknown }).content;
}

export function hasImages(message: AgentMessage): boolean {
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

export function withoutImages(message: AgentMessage): AgentMessage {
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

export function withoutPiImages(content: PiContent[]): PiContent[] {
  const kept = content.filter((block) => block.type !== "image");
  if (kept.length === content.length) return content;
  return [...kept, { type: "text", text: OMITTED_IMAGES_TEXT }];
}

export function imageEvidenceDetails(content: PiContent[]): Record<string, unknown> | undefined {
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

export function restoreInitialObservation(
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

export function restoreBufferedToolImages(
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

export function rememberToolImages(
  bufferedToolContent: Map<string, PiContent[]>,
  toolCallId: string,
  content: PiContent[],
): void {
  if (!content.some((block) => block.type === "image")) return;
  bufferedToolContent.set(toolCallId, content);
}

export function imageIsolationFailure(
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
