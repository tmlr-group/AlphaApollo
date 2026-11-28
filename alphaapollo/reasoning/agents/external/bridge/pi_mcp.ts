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

// Pi bridge protocol requests over one owned MCP stdio process.

import { spawn, type ChildProcess } from "node:child_process";

export const REJECTION_META_KEY = "alphaapollo/rejected-tool-call";

export interface StdioServer {
  command: string;
  args?: string[];
  env?: Record<string, string>;
}

export interface McpContentBlock {
  type: string;
  text?: string;
  data?: string;
  mimeType?: string;
}


/** One MCP server over stdio: spawn, request, close. */
export class McpStdioClient {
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
