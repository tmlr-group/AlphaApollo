"""Fixed, standard-library-only reader copied into the isolated workspace.

The model supplies data to four operations, never Python or a shell command.
This is deliberately not an arbitrary-code sandbox.
"""

import fnmatch
import hashlib
import json
import os
import stat
import sys

MAX_FILE_BYTES = 65536
MAX_TOTAL_BYTES = 262144
MAX_OUTPUT_BYTES = 1024
WORKER_LIMITS = {
    "address_space": 268435456,
    "cpu_seconds": 2,
    "open_files": 64,
    "processes_per_real_uid": 128,
}


def normalized_path(value):
    if not isinstance(value, str) or len(value) > 240 or "\x00" in value or "\\" in value:
        raise ValueError("invalid workspace path")
    if value in (".", "/workspace", "/workspace/"):
        return "."
    if value.startswith("/workspace/"):
        value = value[len("/workspace/") :]
    value = value.removesuffix("/")  # "obs/" names the directory obs.
    if value.startswith("/") or any(x in ("", ".", "..") for x in value.split("/")):
        raise ValueError("path must remain in the registered workspace")
    return value


def read_registered(root, name):
    directory = os.dup(root)
    try:
        parts = name.split("/")
        for part in parts[:-1]:
            child = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=directory)
            os.close(directory)
            directory = child
        descriptor = os.open(
            parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory
        )
        with os.fdopen(descriptor, "rb") as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_size > MAX_FILE_BYTES:
                raise ValueError("unapproved file type or size")
            data = stream.read(MAX_FILE_BYTES + 1)
            if len(data) > MAX_FILE_BYTES:
                raise ValueError("file is too large")
            return data
    finally:
        os.close(directory)


def bounded_output(value, output_bytes=MAX_OUTPUT_BYTES):
    data = value.encode("utf-8")
    if len(data) > output_bytes:
        return data[: output_bytes - 80].decode("utf-8", "ignore") + (
            "\n[Output truncated; narrow the query or use read offset/limit.]"
        )
    return value


def execute(files, tool, arguments, output_bytes=MAX_OUTPUT_BYTES):
    allowed = {
        "ls": {"path"},
        "read": {"path", "offset", "limit"},
        "grep": {"path", "pattern"},
        "find": {"path", "pattern"},
    }
    if tool not in allowed or not isinstance(arguments, dict) or set(arguments) - allowed[tool]:
        raise ValueError("unsupported read-only operation")
    path = normalized_path(arguments.get("path", "."))
    names = [name for name in files if path == "." or name == path or name.startswith(path + "/")]
    if not names:
        raise ValueError("path is not registered")
    if tool == "ls":
        return bounded_output("\n".join(names), output_bytes)
    if tool == "read":
        if path not in files:
            raise ValueError("read requires a registered file")
        offset, limit = arguments.get("offset", 1), arguments.get("limit", 100)
        if type(offset) is not int or not 1 <= offset <= MAX_FILE_BYTES:
            raise ValueError("invalid offset")
        if type(limit) is not int or not 1 <= limit <= 100:
            raise ValueError("invalid line limit")
        lines = files[path].splitlines()
        end = min(len(lines), offset - 1 + limit)
        # Stop at a line boundary within the output bound so the continuation
        # offset survives; generic truncation would cut it off mid-line.
        budget, shown, used = output_bytes - 80, [], 0
        for line in lines[offset - 1 : end]:
            size = len(line.encode("utf-8")) + (1 if shown else 0)
            if used + size > budget:
                break
            shown.append(line)
            used += size
        following = offset + len(shown)
        if not shown and offset <= end:
            # One line longer than the bound: show its prefix and move past it.
            prefix = lines[offset - 1].encode("utf-8")[:budget].decode("utf-8", "ignore")
            shown, following = [prefix + " [line truncated]"], offset + 1
        output = "\n".join(shown)
        if following <= len(lines):
            output += f"\n[More lines available; next offset: {following}.]"
        return bounded_output(output, output_bytes)
    pattern = arguments.get("pattern")
    if not isinstance(pattern, str) or not 1 <= len(pattern) <= 128:
        raise ValueError("invalid search pattern")
    if tool == "find":
        return bounded_output(
            "\n".join(name for name in names if fnmatch.fnmatchcase(name, pattern)),
            output_bytes,
        )
    return bounded_output(
        "\n".join(
            f"{name}:{index}:{line}"
            for name in names
            for index, line in enumerate(files[name].splitlines(), 1)
            if pattern in line
        )
        or "No literal matches in approved files.",
        output_bytes,
    )


def kernel_facts(*, writable=False, process_limit=True, root_mode=None):
    import resource

    targets = {
        resource.RLIMIT_AS: WORKER_LIMITS["address_space"],
        resource.RLIMIT_CPU: WORKER_LIMITS["cpu_seconds"],
        resource.RLIMIT_NOFILE: WORKER_LIMITS["open_files"],
        resource.RLIMIT_FSIZE: MAX_FILE_BYTES if writable else 0,
        resource.RLIMIT_CORE: 0,
    }
    if process_limit:
        targets[resource.RLIMIT_NPROC] = WORKER_LIMITS["processes_per_real_uid"]
    limits = {}
    for kind, target in targets.items():
        _, hard = resource.getrlimit(kind)
        value = target if hard == resource.RLIM_INFINITY else min(hard, target)
        resource.setrlimit(kind, (value, value))
        limits[str(kind)] = list(resource.getrlimit(kind))
    with open("/proc/self/status") as handle:
        status = dict(line.split(":", 1) for line in handle if ":" in line)
    if os.getuid() != 65532 or os.getgid() != 65532:
        raise ValueError("workspace worker must be non-root")
    if int(status["CapEff"].strip(), 16) or int(status["NoNewPrivs"].strip()) != 1:
        raise ValueError("workspace privilege boundary unavailable")
    with open("/proc/self/mountinfo") as handle:
        mounts = {parts[4]: parts[5].split(",") for parts in (line.split() for line in handle)}
    mode = root_mode or ("rw" if writable else "ro")
    if "ro" not in mounts.get("/", ()) or not {mode, "noexec", "nodev", "nosuid"}.issubset(
        mounts.get("/workspace", ())
    ):
        raise ValueError("workspace mount boundary unavailable")
    # Interfaces only: /sys/class/net may also hold regular files such as the
    # bonding driver's bonding_masters on hosts that load that module.
    interfaces = {
        name for name in os.listdir("/sys/class/net") if os.path.isdir("/sys/class/net/" + name)
    }
    if interfaces - {"lo"}:
        raise ValueError("workspace network boundary unavailable")
    return {
        "uid": os.getuid(),
        "gid": os.getgid(),
        "capabilities": 0,
        "no_new_privileges": True,
        "root_readonly": True,
        "workspace_readonly_noexec_nodev_nosuid": not writable,
        "workspace_writable_noexec_nodev_nosuid": writable,
        "shared_uid_nproc_changed": process_limit,
        "network_interfaces": ["lo"],
        "rlimits": limits,
        "resource_scope": "fixed worker process; not arbitrary shell or cgroup quotas",
    }


def main():
    facts = kernel_facts()
    if len(sys.argv) != 2 or len(sys.argv[1].encode()) > 4096:
        raise ValueError("invalid reader protocol")
    request = json.loads(sys.argv[1])
    if not isinstance(request, dict) or set(request) != {"tool", "arguments"}:
        raise ValueError("invalid reader protocol")
    with open("/opt/workspace-manifest.json", "rb") as handle:
        manifest = json.load(handle)
    if not isinstance(manifest, dict) or not 1 <= len(manifest) <= 32:
        raise ValueError("invalid workspace manifest")
    files, total = {}, 0
    root = os.open("/workspace", os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        for name, digest in sorted(manifest.items()):
            if normalized_path(name) != name or name == ".":
                raise ValueError("invalid registered path")
            data = read_registered(root, name)
            total += len(data)
            if total > MAX_TOTAL_BYTES or hashlib.sha256(data).hexdigest() != digest:
                raise ValueError("workspace content identity changed")
            files[name] = data.decode("utf-8")
    finally:
        os.close(root)
    output = execute(files, request["tool"], request["arguments"])
    print(json.dumps({"stdout": output, "kernel_facts": facts}, ensure_ascii=True))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        # A malformed snapshot or failed isolation check must not disclose image
        # files or partial registered content through a traceback.
        print(json.dumps({"error": "Read-only workspace execution was refused."}))
        raise SystemExit(1) from None
