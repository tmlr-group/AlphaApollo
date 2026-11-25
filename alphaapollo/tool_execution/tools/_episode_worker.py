"""Fixed file operations over the episode workspace layout; nothing is executed.

/workspace is the harness area, mounted read-only. notes/ and scripts/ are the
agent's writable submounts; robokit/, skills/ and memory/ are read-only public
snapshots verified against their registered checksums. Harness files are read
lazily: only the files an operation needs are opened.
"""

import fnmatch
import hashlib
import json
import os
import runpy
import stat
import sys

OUTPUT_BYTES = 8192
MAX_HARNESS_ENTRIES = 4096
MAX_TEXT_BYTES = 4 * 1024 * 1024
MAX_GREP_BYTES = 16 * 1024 * 1024
AGENT_DIRS = ("notes", "scripts")
PUBLIC_DIRS = ("robokit", "skills", "memory")
TEXT_SUFFIXES = (".md", ".jsonl", ".json", ".txt", ".py", ".yaml", ".yml")


class Refusal(Exception):
    """A request the agent can correct; reported as tool output."""


def harness_names(root):
    """Regular files in the harness area, excluding the mounted subtrees."""

    names = []

    def walk(directory, prefix):
        for entry in sorted(os.listdir(directory)):
            relative = prefix + entry
            if not prefix and entry in AGENT_DIRS + PUBLIC_DIRS:
                continue
            info = os.stat(entry, dir_fd=directory, follow_symlinks=False)
            if stat.S_ISDIR(info.st_mode):
                child = os.open(
                    entry, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=directory
                )
                try:
                    walk(child, relative + "/")
                finally:
                    os.close(child)
            elif stat.S_ISREG(info.st_mode) and not entry.startswith("."):
                names.append(relative)
            if len(names) > MAX_HARNESS_ENTRIES:
                raise ValueError("harness area has too many entries")

    walk(root, "")
    return names


def read_harness(root, name):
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
            if not stat.S_ISREG(info.st_mode) or info.st_size > MAX_TEXT_BYTES:
                raise Refusal(f"{name} is not a readable text file.")
            data = stream.read(MAX_TEXT_BYTES + 1)
    finally:
        os.close(directory)
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        raise Refusal(f"{name} is not UTF-8 text.") from None


def under(name, path):
    return path == "." or name == path or name.startswith(path + "/")


def listing(names, path):
    """Direct children of ``path``; directories end with '/'."""

    if path in names:
        return path
    children = set(d + "/" for d in AGENT_DIRS) if path == "." else set()
    for name in names:
        if under(name, path) and name != path:
            rest = name if path == "." else name[len(path) + 1 :]
            head, _, tail = rest.partition("/")
            children.add(head + "/" if tail else head)
    if not children and path not in AGENT_DIRS:
        raise Refusal(f"No such path: {path}")
    return "\n".join(sorted(children))


def operate(core, request, public, agent, harness, root):
    tool, arguments = request["tool"], request["arguments"]
    path = core["normalized_path"](arguments.get("path", "."))
    texts = {**public, **agent}
    names = sorted({*texts, *harness})
    if tool == "ls":
        return core["bounded_output"](listing(names, path), OUTPUT_BYTES)
    if tool == "find":
        matches = [
            n for n in names if under(n, path) and fnmatch.fnmatchcase(n, arguments["pattern"])
        ]
        return core["bounded_output"]("\n".join(matches) or "No matching paths.", OUTPUT_BYTES)
    if tool == "read":
        if path in texts:
            text = texts[path]
        elif path in harness:
            text = read_harness(root, path)
        else:
            raise Refusal(f"No such file: {path}")
        return core["execute"]({path: text}, "read", arguments, OUTPUT_BYTES)
    if tool == "grep":
        pattern, scanned, rows = arguments["pattern"], 0, []
        for name in names:
            if not under(name, path) or not name.endswith(TEXT_SUFFIXES):
                continue
            text = texts[name] if name in texts else read_harness(root, name)
            scanned += len(text)
            if scanned > MAX_GREP_BYTES:
                rows.append("[Search stopped at its scan bound; narrow the path.]")
                break
            rows += [
                f"{name}:{index}:{line}"
                for index, line in enumerate(text.splitlines(), 1)
                if pattern in line
            ]
        return core["bounded_output"]("\n".join(rows) or "No literal matches.", OUTPUT_BYTES)
    raise ValueError("unsupported workspace operation")


def check_mounts():
    with open("/proc/self/mountinfo") as handle:
        mounts = {p[4]: p[5].split(",") for p in (line.split() for line in handle)}
    for name in AGENT_DIRS:
        if not {"rw", "noexec", "nodev", "nosuid"}.issubset(mounts.get("/workspace/" + name, ())):
            raise ValueError("agent area must be writable and noexec")
    for name in PUBLIC_DIRS:
        target = "/workspace/" + name
        if target in mounts and not {"ro", "noexec", "nodev", "nosuid"}.issubset(mounts[target]):
            raise ValueError("public snapshot must remain read-only")


def main():
    core = runpy.run_path("/opt/readonly-core.py")
    bounded = runpy.run_path("/opt/bounded-core.py")
    facts = core["kernel_facts"](writable=True, process_limit=False, root_mode="ro")
    check_mounts()
    facts.update(
        {
            "workspace_readonly_noexec_nodev_nosuid": True,
            "workspace_writable_noexec_nodev_nosuid": False,
            "agent_area_writable_noexec_nodev_nosuid": True,
            "public_readonly_noexec_nodev_nosuid": True,
        }
    )
    if len(sys.argv) != 2 or len(sys.argv[1].encode("utf-8")) > bounded["MAX_REQUEST_BYTES"]:
        raise ValueError("invalid workspace protocol")
    request = json.loads(sys.argv[1])
    if not isinstance(request, dict) or set(request) != {"tool", "arguments", "written"}:
        raise ValueError("invalid workspace protocol")
    with open("/opt/workspace-manifest.json") as handle:
        manifest = json.load(handle)
    root = os.open("/workspace", os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        public, total = {}, 0
        for name, digest in sorted(manifest.items()):
            if (
                not name.startswith(tuple(d + "/" for d in PUBLIC_DIRS))
                or core["normalized_path"](name) != name
            ):
                raise ValueError("invalid public manifest path")
            data = core["read_registered"](root, name)
            total += len(data)
            if total > 262144 or hashlib.sha256(data).hexdigest() != digest:
                raise ValueError("public snapshot identity changed")
            public[name] = data.decode("utf-8")
        agent = bounded["inventory"](root, request["written"], core["read_registered"])
        if request["tool"] == "pi_operation":
            # Pi's own file tools (pi_file_tools.mjs); see _pi_operations.py.
            pi = runpy.run_path("/opt/pi-operations.py")
            tree = pi["Tree"](root, harness_names(root), {**public, **agent}, AGENT_DIRS)
            try:
                result = pi["operate"](
                    tree, request["arguments"], bounded["write_file"], bounded["writable_path"]
                )
                output, refused = json.dumps(result, ensure_ascii=False), False
            except pi["Refusal"] as refusal:
                output, refused = str(refusal), True
        elif request["tool"] == "write":
            result = bounded["write_file"](root, agent, request["arguments"])
            output, refused = json.dumps(result, sort_keys=True), False
        else:
            try:
                output, refused = (
                    operate(core, request, public, agent, harness_names(root), root),
                    False,
                )
            except Refusal as refusal:
                output, refused = str(refusal), True
        print(
            json.dumps(
                {"stdout": output, "refused": refused, "kernel_facts": facts}, ensure_ascii=True
            )
        )
    finally:
        os.close(root)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        print(json.dumps({"error": "Episode workspace operation was refused."}))
        raise SystemExit(1) from None
