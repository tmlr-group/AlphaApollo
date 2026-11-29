// Pi Coding Agent's own file tools, executed against one episode container.
//
//   node pi_file_tools.mjs describe <pi package dir>
//   node pi_file_tools.mjs call <pi package dir> < request.json
//
// The tool code is Pi's (createReadToolDefinition and friends). Every file
// access goes through custom operations that run one fixed operation inside
// the episode container (_pi_operations.py); the host file system is never
// read or written. Pi's grep starts ripgrep from its agent directory's bin/;
// this process points that directory at a private temporary one whose `rg`
// forwards the argument list to the container's `search` operation.

import { spawn } from "node:child_process";
import { chmodSync, mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { pathToFileURL } from "node:url";

const ROOT = "/workspace";
const TOOLS = ["read", "ls", "grep", "find", "write"];
const SHIM_ENV = "ALPHAAPOLLO_PI_SEARCH";
const MAX_WORKER_OUTPUT = 8 * 1024 * 1024;

async function readStdin() {
  const chunks = [];
  for await (const chunk of process.stdin) chunks.push(chunk);
  return JSON.parse(Buffer.concat(chunks).toString("utf8"));
}

function workerArgv(request, operation) {
  const payload = JSON.stringify({ tool: "pi_operation", arguments: operation, written: request.written });
  return [...request.engine.slice(1), "exec", request.container, request.python,
    "-I", "-S", "-B", "-u", "/opt/workspace-reader.py", payload];
}

// One operation in the container. Resolves to the operation's result;
// a refusal becomes an Error whose message Pi shows the model.
function makeOperation(request, facts) {
  return (operation) => new Promise((resolve, reject) => {
    const child = spawn(request.engine[0], workerArgv(request, operation), {
      env: request.engine_env, stdio: ["ignore", "pipe", "ignore"],
    });
    const chunks = [];
    let size = 0;
    child.stdout.on("data", (chunk) => {
      size += chunk.length;
      if (size > MAX_WORKER_OUTPUT) child.kill("SIGKILL");
      else chunks.push(chunk);
    });
    child.on("error", reject);
    child.on("close", () => {
      let reply;
      try {
        reply = JSON.parse(Buffer.concat(chunks).toString("utf8"));
      } catch {
        reject(new WorkspaceFailure("episode workspace operation failed"));
        return;
      }
      if (typeof reply.stdout !== "string" || reply.kernel_facts === undefined) {
        reject(new WorkspaceFailure("episode workspace operation failed"));
        return;
      }
      facts.push(reply.kernel_facts);
      if (reply.refused) reject(new Error(reply.stdout));
      else resolve(JSON.parse(reply.stdout));
    });
  });
}

class WorkspaceFailure extends Error {}

function definitions(pi, run, writes) {
  const kinds = new Map();
  const kind = async (path) => {
    if (!kinds.has(path)) kinds.set(path, (await run({ op: "stat", path })).kind);
    return kinds.get(path);
  };
  const isDirectory = (value) => ({ isDirectory: () => value });
  return {
    read: pi.createReadToolDefinition(ROOT, {
      // Frames are stored exactly as the planner received them.
      autoResizeImages: false,
      operations: {
        access: async (path) => { await run({ op: "access", path }); },
        detectImageMimeType: async (path) => (await run({ op: "mime", path })).mime,
        readFile: async (path) => Buffer.from((await run({ op: "read", path })).base64, "base64"),
      },
    }),
    ls: pi.createLsToolDefinition(ROOT, {
      operations: {
        exists: async (path) => (await kind(path)) !== null,
        stat: async (path) => {
          const found = await kind(path);
          if (found === null) throw new Error(`ENOENT: no such file or directory, stat '${path}'`);
          return isDirectory(found === "dir");
        },
        readdir: async (path) => {
          const { entries } = await run({ op: "readdir", path });
          for (const [name, dir] of entries) kinds.set(`${path.replace(/\/$/, "")}/${name}`, dir ? "dir" : "file");
          return entries.map(([name]) => name);
        },
      },
    }),
    find: pi.createFindToolDefinition(ROOT, {
      operations: {
        exists: async (path) => (await kind(path)) !== null,
        glob: async (pattern, cwd, options) => (await run({ op: "glob", pattern, cwd, limit: options.limit })).paths,
      },
    }),
    grep: pi.createGrepToolDefinition(ROOT, {
      operations: {
        isDirectory: async (path) => {
          const found = await kind(path);
          if (found === null) throw new Error(`ENOENT: no such file or directory, stat '${path}'`);
          return found === "dir";
        },
        readFile: async (path) => Buffer.from((await run({ op: "read", path })).base64, "base64").toString("utf8"),
      },
    }),
    write: pi.createWriteToolDefinition(ROOT, {
      operations: {
        mkdir: async (path) => { await run({ op: "mkdir", path }); },
        writeFile: async (path, content) => {
          writes.push((await run({ op: "write", path, content })).written);
        },
      },
    }),
  };
}

// The `rg` Pi finds first: forward its arguments to the container's search.
function installSearchShim(agentDir) {
  const bin = join(agentDir, "bin");
  mkdirSync(bin, { recursive: true });
  const shim = join(bin, "rg");
  writeFileSync(shim, `#!${process.execPath}
const { spawnSync } = require("node:child_process");
const request = JSON.parse(process.env.${SHIM_ENV});
const payload = JSON.stringify({ tool: "pi_operation", arguments: { op: "search", argv: process.argv.slice(2) }, written: request.written });
const done = spawnSync(request.engine[0], [...request.engine.slice(1), "exec", request.container, request.python,
  "-I", "-S", "-B", "-u", "/opt/workspace-reader.py", payload], { env: request.engine_env, maxBuffer: ${MAX_WORKER_OUTPUT} });
let reply;
try { reply = JSON.parse(String(done.stdout)); } catch { process.stderr.write("rg: episode workspace search failed\\n"); process.exit(2); }
if (reply.refused || typeof reply.stdout !== "string") { process.stderr.write("rg: " + (reply.stdout || "search failed") + "\\n"); process.exit(2); }
const result = JSON.parse(reply.stdout);
if (result.stdout) process.stdout.write(result.stdout + "\\n");
if (result.stderr) process.stderr.write(result.stderr + "\\n");
process.exitCode = result.code;
`);
  chmodSync(shim, 0o700);
}

async function loadPi(pkg) {
  return import(pathToFileURL(join(pkg, "dist", "core", "tools", "index.js")).href);
}

function publicSchema(value) {
  return JSON.parse(JSON.stringify(value));
}

async function main() {
  const [mode, pkg] = process.argv.slice(2);
  const agentDir = mkdtempSync(join(tmpdir(), "apollo-pi-tools-"));
  // Pi reads these when its modules load: keep it offline and in this directory.
  process.env.PI_CODING_AGENT_DIR = agentDir;
  process.env.PI_OFFLINE = "1";
  process.env.PI_TELEMETRY = "0";
  process.env.PI_SKIP_VERSION_CHECK = "1";
  try {
    if (mode === "describe") {
      const pi = await loadPi(pkg);
      const tools = definitions(pi, async () => ({}), []);
      process.stdout.write(JSON.stringify(TOOLS.map((name) => ({
        name,
        description: tools[name].description,
        parameters: publicSchema(tools[name].parameters),
      }))));
      return;
    }
    if (mode !== "call") throw new Error("usage: pi_file_tools.mjs describe|call <pi package>");
    const request = await readStdin();
    if (!TOOLS.includes(request.tool)) throw new Error("unsupported tool");
    installSearchShim(agentDir);
    const { engine, engine_env, container, python, written } = request;
    process.env[SHIM_ENV] = JSON.stringify({ engine, engine_env, container, python, written });
    const pi = await loadPi(pkg);
    const facts = [];
    const writes = [];
    const tool = definitions(pi, makeOperation(request, facts), writes)[request.tool];
    let result;
    try {
      result = await tool.execute(request.call_id, request.arguments, undefined, undefined, undefined);
      result = { content: result.content, isError: false };
    } catch (error) {
      if (error instanceof WorkspaceFailure) throw error;
      // Pi's agent loop reports a thrown tool error as its message.
      result = { content: [{ type: "text", text: error instanceof Error ? error.message : String(error) }], isError: true };
    }
    process.stdout.write(JSON.stringify({ ...result, writes, kernel_facts: facts }));
  } finally {
    rmSync(agentDir, { recursive: true, force: true });
  }
}

main().catch((error) => {
  process.stderr.write(`${error instanceof Error ? error.message : String(error)}\n`);
  process.exit(1);
});
