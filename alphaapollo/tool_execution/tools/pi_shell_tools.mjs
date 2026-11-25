// Pi Coding Agent's own `bash` and `edit`, executed against one episode container.
//
//   node pi_shell_tools.mjs describe <pi package dir>
//   node pi_shell_tools.mjs call <pi package dir> < request.json
//
// The tool code is Pi's (createBashToolDefinition, createEditToolDefinition):
// its descriptions, schemas, output truncation and exit-code texts. `bash`
// runs the command inside the episode container through the fixed runner
// (_shell_runner.py); `edit` reads and writes through the same container
// operations as Pi's file tools (_pi_operations.py). Nothing runs on, reads
// from or writes to the host. pi_file_tools.mjs stays as it is, so the
// identity of a workspace without the shell does not change.

import { spawn } from "node:child_process";
import { mkdtempSync, rmSync, statSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { pathToFileURL } from "node:url";

const ROOT = "/workspace";
const TOOLS = ["bash", "edit"];
const MAX_WORKER_OUTPUT = 8 * 1024 * 1024;
const MAX_STATUS_BYTES = 64 * 1024;
const STATUS_PREFIX = "APOLLO-SHELL-STATUS ";
// After the host asks the runner to stop, how long it may take to kill the command.
const STOP_GRACE_MS = 10_000;

class WorkspaceFailure extends Error {}

// SIGTERM from the host (pi_shell_tools.py) stops the running command through the
// same path as a timeout: the runner kills it and everything it started.
const hostStops = new Set();
let hostStopRequested = false;
function onHostStop() {
  hostStopRequested = true;
  for (const stop of hostStops) stop();
}

async function readStdin() {
  const chunks = [];
  for await (const chunk of process.stdin) chunks.push(chunk);
  return JSON.parse(Buffer.concat(chunks).toString("utf8"));
}

// One file operation in the container (the same protocol as pi_file_tools.mjs).
function makeOperation(request, facts) {
  return (operation) => new Promise((resolve, reject) => {
    const payload = JSON.stringify({ tool: "pi_operation", arguments: operation, written: request.written });
    const child = spawn(request.engine[0], [...request.engine.slice(1), "exec", request.container, request.python,
      "-I", "-S", "-B", "-u", "/opt/workspace-reader.py", payload],
    { env: request.engine_env, stdio: ["ignore", "pipe", "ignore"] });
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
      if (reply.refused) {
        // Pi's edit reports a missing file by its error code, like node:fs.
        const error = new Error(reply.stdout);
        const code = /^(E[A-Z]+):/.exec(reply.stdout);
        if (code) error.code = code[1];
        reject(error);
      } else resolve(JSON.parse(reply.stdout));
    });
  });
}

// When the robot relay last noted an action of the command's program (ms), or null.
function lastActivity(path) {
  try {
    return statSync(path).mtimeMs;
  } catch {
    return null;
  }
}

// Pi's BashOperations: the command runs in the container, never on the host.
// `receipt` collects what the harness records about the call.
function bashOperations(request, receipt) {
  const shell = request.shell;
  return {
    exec: (command, _cwd, { onData, timeout }) => new Promise((resolve, reject) => {
      if (timeout !== undefined && (!Number.isFinite(timeout) || timeout <= 0)) {
        reject(new Error("Invalid timeout: must be a finite number of seconds"));
        return;
      }
      // The model may ask for less than the configured limit, never for more; a
      // smaller value it asked for also bounds a call that drove the robot.
      const requested = timeout ?? Infinity;
      let limit = Math.min(requested, shell.timeout_s);
      const started = Date.now();
      const child = spawn(request.engine[0], [...request.engine.slice(1), "exec", "--interactive",
        request.container, request.python, "-I", "-S", "-B", "-u", "/opt/shell-runner.py"],
      { env: request.engine_env, stdio: ["pipe", "pipe", "pipe"] });
      let timer, stopTimer;
      let timedOut = false;
      let capped = false;
      let extended = false;
      let stoppedByHost = false;
      let received = 0;
      let errors = Buffer.alloc(0);
      const stop = () => {
        child.stdin.end(); // The runner kills the command and everything it started.
        stopTimer ??= setTimeout(() => child.kill("SIGKILL"), STOP_GRACE_MS);
      };
      const stopByHost = () => {
        stoppedByHost = true;
        stop();
      };
      // A call that drove the robot may run longer (shell.robot_timeout_s), but only
      // while its program keeps acting: it is stopped `idle` seconds after the last
      // robot action. The relay touches shell.activity_file before and after each
      // action, so its time is the last robot activity.
      const idle = limit;
      const expire = () => {
        const robotLimit = Math.min(requested, shell.robot_timeout_s);
        const acted = robotLimit > idle && shell.activity_file ? lastActivity(shell.activity_file) : null;
        if (acted !== null) {
          const due = Math.min(started + robotLimit * 1000, acted + idle * 1000);
          if (due > Date.now()) {
            extended = true;
            limit = Math.round((due - started) / 1000);
            timer = setTimeout(expire, due - Date.now());
            return;
          }
        }
        timedOut = true;
        stop();
      };
      timer = setTimeout(expire, limit * 1000);
      hostStops.add(stopByHost);
      if (hostStopRequested) stopByHost();
      child.stdin.on("error", () => {});
      child.stdin.write(`${JSON.stringify({ command, env: shell.env, limits: shell.limits, threads: shell.threads })}\n`);
      child.stdout.on("data", (chunk) => {
        const room = shell.output_limit - received;
        received += chunk.length;
        if (capped) return;
        if (chunk.length <= room) {
          onData(chunk);
          return;
        }
        capped = true;
        if (room > 0) onData(chunk.subarray(0, room));
        onData(Buffer.from(`\n[Output limit of ${shell.output_limit} bytes reached; the command was stopped.]\n`));
        stop();
      });
      child.stderr.on("data", (chunk) => {
        errors = Buffer.concat([errors, chunk]).subarray(-MAX_STATUS_BYTES);
      });
      child.on("error", reject);
      child.on("close", () => {
        clearTimeout(timer);
        clearTimeout(stopTimer);
        hostStops.delete(stopByHost);
        let status = null;
        for (const line of errors.toString("utf8").split("\n")) {
          if (!line.startsWith(STATUS_PREFIX)) continue;
          try { status = JSON.parse(line.slice(STATUS_PREFIX.length)); } catch { status = null; }
        }
        Object.assign(receipt, {
          command_bytes: Buffer.byteLength(command),
          exit_code: status?.exit_code ?? null,
          duration_s: (Date.now() - started) / 1000,
          timeout_s: limit,
          timed_out: timedOut,
          timeout_extended: extended,
          output_bytes: received,
          output_capped: capped,
          stopped_by_host: stoppedByHost,
          // Without a status the runner itself was lost; the harness restarts the container.
          lost: status === null,
          runner: status,
        });
        if (timedOut) reject(new Error(`timeout:${limit}`));
        else resolve({ exitCode: status?.exit_code ?? null });
      });
    }),
  };
}

function definitions(pi, request, run, writes, receipt) {
  return {
    bash: pi.createBashToolDefinition(ROOT, {
      operations: bashOperations(request, receipt),
      // Pi's session variables describe the host process; the command gets none of them.
      exposeSessionEnvironment: false,
    }),
    edit: pi.createEditToolDefinition(ROOT, {
      operations: {
        access: async (path) => { await run({ op: "access", path }); },
        readFile: async (path) => Buffer.from((await run({ op: "read", path })).base64, "base64"),
        writeFile: async (path, content) => {
          writes.push({ ...(await run({ op: "write", path, content })).written, content });
        },
      },
    }),
  };
}

async function loadPi(pkg) {
  return import(pathToFileURL(join(pkg, "dist", "core", "tools", "index.js")).href);
}

async function main() {
  const [mode, pkg] = process.argv.slice(2);
  if (mode === "call") process.on("SIGTERM", onHostStop);
  const agentDir = mkdtempSync(join(tmpdir(), "apollo-pi-shell-"));
  // Pi reads these when its modules load: keep it offline and in this directory.
  process.env.PI_CODING_AGENT_DIR = agentDir;
  process.env.PI_OFFLINE = "1";
  process.env.PI_TELEMETRY = "0";
  process.env.PI_SKIP_VERSION_CHECK = "1";
  // Pi saves the full output of a truncated command here; removed with the directory.
  process.env.TMPDIR = agentDir;
  try {
    const pi = await loadPi(pkg);
    if (mode === "describe") {
      const tools = definitions(pi, { shell: {} }, async () => ({}), [], {});
      process.stdout.write(JSON.stringify(TOOLS.map((name) => ({
        name,
        description: tools[name].description,
        parameters: JSON.parse(JSON.stringify(tools[name].parameters)),
      }))));
      return;
    }
    if (mode !== "call") throw new Error("usage: pi_shell_tools.mjs describe|call <pi package>");
    const request = await readStdin();
    if (!TOOLS.includes(request.tool)) throw new Error("unsupported tool");
    const facts = [];
    const writes = [];
    const receipt = {};
    const tool = definitions(pi, request, makeOperation(request, facts), writes, receipt)[request.tool];
    const input = tool.prepareArguments ? tool.prepareArguments(request.arguments) : request.arguments;
    let result;
    try {
      result = await tool.execute(request.call_id, input, undefined, undefined, undefined);
      result = { content: result.content, isError: result.isError === true };
    } catch (error) {
      if (error instanceof WorkspaceFailure) throw error;
      // Pi's agent loop reports a thrown tool error as its message.
      result = { content: [{ type: "text", text: error instanceof Error ? error.message : String(error) }], isError: true };
    }
    process.stdout.write(JSON.stringify({ ...result, writes, kernel_facts: facts, shell: receipt }));
  } finally {
    rmSync(agentDir, { recursive: true, force: true });
  }
}

main().catch((error) => {
  process.stderr.write(`${error instanceof Error ? error.message : String(error)}\n`);
  process.exit(1);
});
