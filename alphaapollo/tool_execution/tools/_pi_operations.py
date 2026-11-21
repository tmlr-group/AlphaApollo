"""File operations behind Pi's own file tools, run inside the episode container.

Pi's ``read``, ``ls``, ``find``, ``write`` and ``grep`` run on the host
(``pi_file_tools.mjs``); every file access they make arrives here as one
operation on an absolute ``/workspace`` path. Nothing outside ``/workspace``
is reachable, and writes keep the episode workspace rules (``notes/<name>``
and ``scripts/<name>``, with the existing quotas).

``grep`` starts ripgrep with a fixed argument list. ``search`` accepts exactly
that list and answers in ripgrep's JSON line format, using Python regular
expressions; no other ripgrep option is accepted.
"""

import base64
import hashlib
import json
import os
import re
import stat

ROOT = "/workspace"
MAX_READ_BYTES = 4 * 1024 * 1024
MAX_SCAN_BYTES = 16 * 1024 * 1024
MAX_SEARCH_MATCHES = 2000
MAX_GLOB_RESULTS = 5000
MAX_PATTERN_CHARS = 512
WRITE_RULE = (
    "Writes are limited to /workspace/notes/<name> and /workspace/scripts/<name> "
    "(at most 16 KiB per file, 32 files and 256 KiB per episode)."
)
# The argument list Pi's grep passes to ripgrep (core/tools/grep.js).
RG_FIXED = ["--no-config", "--json", "--line-number", "--color=never", "--hidden"]
_IMAGE_MAGIC = ((b"\x89PNG\r\n\x1a\n", "image/png"), (b"\xff\xd8\xff", "image/jpeg"))


class Refusal(Exception):
    """A request the agent can correct; Pi reports the message as the tool error."""


def workspace_name(path):
    """``/workspace/a/b`` -> ``a/b``; ``/workspace`` -> ``.``."""

    if not isinstance(path, str) or not path or len(path) > 1024 or "\x00" in path:
        raise Refusal("Invalid path.")
    if path != ROOT and not path.startswith(ROOT + "/"):
        raise Refusal(f"Path is outside /workspace: {path}")
    rest = path[len(ROOT) :].strip("/")
    if not rest:
        return "."
    if any(part in ("", ".", "..") for part in rest.split("/")):
        raise Refusal(f"Path is outside /workspace: {path}")
    return rest


def absolute(name):
    return ROOT if name == "." else ROOT + "/" + name


class Tree:
    """The workspace as the episode worker sees it: harness, agent and public files."""

    def __init__(self, root, harness, texts, agent_dirs):
        self.root = root
        self.texts = texts
        self.files = sorted({*harness, *texts})
        self.dirs = {".", *agent_dirs}
        for name in self.files:
            parts = name.split("/")
            for index in range(1, len(parts)):
                self.dirs.add("/".join(parts[:index]))

    def kind(self, name):
        if name in self.dirs:
            return "dir"
        if name in self.texts or name in self.files:
            return "file"
        return None

    def read(self, name, limit=MAX_READ_BYTES):
        if name in self.texts:
            return self.texts[name].encode("utf-8")
        directory = os.dup(self.root)
        try:
            parts = name.split("/")
            for part in parts[:-1]:
                child = os.open(
                    part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=directory
                )
                os.close(directory)
                directory = child
            descriptor = os.open(
                parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory
            )
            with os.fdopen(descriptor, "rb") as stream:
                info = os.fstat(stream.fileno())
                if not stat.S_ISREG(info.st_mode) or info.st_size > limit:
                    raise Refusal(f"{absolute(name)} is larger than {limit} bytes.")
                return stream.read(limit + 1)
        finally:
            os.close(directory)

    def entries(self, name):
        """Direct children of a directory as ``(child, is_dir)``."""

        prefix = "" if name == "." else name + "/"
        children = {}
        for candidate in (*self.dirs, *self.files):
            if candidate != "." and candidate.startswith(prefix) and candidate != name:
                head, _, tail = candidate[len(prefix) :].partition("/")
                children[head] = children.get(head, False) or bool(tail) or candidate in self.dirs
        return sorted(children.items())

    def walk(self, name):
        """Every file and directory strictly below ``name``."""

        prefix = "" if name == "." else name + "/"
        found = [(d, True) for d in self.dirs if d != "." and d.startswith(prefix)]
        found += [(f, False) for f in self.files if f.startswith(prefix)]
        return sorted(found)


def glob_regex(pattern):
    """A glob as a regular expression: ``*`` and ``?`` stay within one path segment."""

    out, index = [], 0
    while index < len(pattern):
        if pattern.startswith("**/", index):
            out.append("(?:.*/)?")
            index += 3
        elif pattern.startswith("**", index):
            out.append(".*")
            index += 2
        elif pattern[index] == "*":
            out.append("[^/]*")
            index += 1
        elif pattern[index] == "?":
            out.append("[^/]")
            index += 1
        elif pattern[index] == "[" and "]" in pattern[index + 2 :]:
            end = pattern.index("]", index + 2)
            body = pattern[index + 1 : end].replace("\\", "\\\\")
            out.append("[" + ("^" + body[1:] if body.startswith("!") else body) + "]")
            index = end + 1
        elif pattern[index] == "{" and "}" in pattern[index:]:
            end = pattern.index("}", index)
            options = pattern[index + 1 : end].split(",")
            out.append("(?:" + "|".join(glob_regex(option) for option in options) + ")")
            index = end + 1
        else:
            out.append(re.escape(pattern[index]))
            index += 1
    return "".join(out)


def _compiled_glob(pattern):
    if not isinstance(pattern, str) or not 1 <= len(pattern) <= MAX_PATTERN_CHARS:
        raise Refusal(f"Use a glob pattern of 1..{MAX_PATTERN_CHARS} characters.")
    try:
        return re.compile(glob_regex(pattern))
    except re.error:
        raise Refusal(f"Invalid glob pattern: {pattern}") from None


def find(tree, pattern, cwd, limit):
    """fd's glob semantics as Pi uses them: basename, or the full path for a pattern with '/'."""

    base = workspace_name(cwd)
    if pattern.startswith("/") or "/" not in pattern:
        full = pattern
    else:
        full = pattern if pattern.startswith("**/") or pattern == "**" else "**/" + pattern
    matcher = _compiled_glob(full)
    limit = max(1, min(int(limit), MAX_GLOB_RESULTS)) if isinstance(limit, int) else 1000
    results = []
    for name, _ in tree.walk(base):
        target = absolute(name) if "/" in pattern else name.rsplit("/", 1)[-1]
        if matcher.fullmatch(target):
            results.append(absolute(name))
            if len(results) >= limit:
                break
    return results


def search_arguments(argv):
    """Pi's ripgrep argument list -> (pattern, path, ignore_case, literal, glob)."""

    if not isinstance(argv, list) or not all(isinstance(a, str) for a in argv):
        raise Refusal("grep arguments are not the expected list.")
    if argv[: len(RG_FIXED)] != RG_FIXED:
        raise Refusal("grep arguments are not the expected list.")
    rest, flags = argv[len(RG_FIXED) :], {}
    while rest and rest[0] != "--":
        option = rest[0]
        if option in ("--ignore-case", "--fixed-strings") and option not in flags:
            flags[option], rest = True, rest[1:]
        elif option == "--glob" and len(rest) > 1 and option not in flags:
            flags[option], rest = rest[1], rest[2:]
        else:
            raise Refusal("grep arguments are not the expected list.")
    if len(rest) != 3 or rest[0] != "--":
        raise Refusal("grep arguments are not the expected list.")
    return (
        rest[1],
        rest[2],
        "--ignore-case" in flags,
        "--fixed-strings" in flags,
        flags.get("--glob"),
    )


def search(tree, argv):
    """Matching lines as ripgrep JSON events; exit code 0 with matches, 1 without, 2 on error."""

    pattern, path, ignore_case, literal, glob = search_arguments(argv)
    if not 1 <= len(pattern) <= MAX_PATTERN_CHARS:
        return {
            "code": 2,
            "stdout": "",
            "stderr": f"rg: pattern must be 1..{MAX_PATTERN_CHARS} characters",
        }
    try:
        regex = re.compile(
            re.escape(pattern) if literal else pattern, re.IGNORECASE if ignore_case else 0
        )
    except re.error as error:
        return {"code": 2, "stdout": "", "stderr": f"rg: regex parse error: {error}"}
    base = workspace_name(path)
    kind = tree.kind(base)
    if kind is None:
        return {
            "code": 2,
            "stdout": "",
            "stderr": f"rg: {path}: No such file or directory (os error 2)",
        }
    names = [base] if kind == "file" else [n for n, is_dir in tree.walk(base) if not is_dir]
    selector = None
    if glob is not None:
        selector = _compiled_glob(
            glob if "/" not in glob or glob.startswith(("**/", "/")) else "**/" + glob
        )
    lines, scanned, matches = [], 0, 0
    for name in names:
        if selector is not None:
            relative = name if base == "." or kind == "file" else name[len(base) + 1 :]
            if not selector.fullmatch(relative if "/" in glob else name.rsplit("/", 1)[-1]):
                continue
        try:
            data = tree.read(name)
        except (Refusal, OSError):
            continue
        scanned += len(data)
        if scanned > MAX_SCAN_BYTES:
            break
        if b"\x00" in data:
            continue  # ripgrep skips binary files.
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            continue
        rows = text.split("\n")
        if rows and rows[-1] == "":
            rows.pop()
        for number, row in enumerate(rows, 1):
            if regex.search(row):
                event = {
                    "type": "match",
                    "data": {
                        "path": {"text": absolute(name)},
                        "lines": {"text": row + "\n"},
                        "line_number": number,
                    },
                }
                lines.append(json.dumps(event, ensure_ascii=False))
                matches += 1
                if matches >= MAX_SEARCH_MATCHES:
                    break
        if matches >= MAX_SEARCH_MATCHES:
            break
    return {"code": 0 if matches else 1, "stdout": "\n".join(lines), "stderr": ""}


def operate(tree, request, write_file, writable_path):
    """One operation; returns a JSON-serializable result or raises Refusal."""

    op = request.get("op")
    if op == "search":
        return search(tree, request.get("argv"))
    if op == "glob":
        return {
            "paths": find(tree, request.get("pattern"), request.get("cwd"), request.get("limit"))
        }
    name = workspace_name(request.get("path"))
    kind = tree.kind(name)
    if op == "stat":
        return {"kind": kind}
    if op == "access":
        if kind != "file":
            raise Refusal(f"ENOENT: no such file or directory, access '{absolute(name)}'")
        return {}
    if op == "mime":
        if kind != "file" or name in tree.texts:
            return {"mime": None}
        head = tree.read(name)[:16]
        return {"mime": next((m for magic, m in _IMAGE_MAGIC if head.startswith(magic)), None)}
    if op == "read":
        if kind != "file":
            raise Refusal(f"ENOENT: no such file or directory, open '{absolute(name)}'")
        data = tree.read(name)
        if len(data) > MAX_READ_BYTES:
            raise Refusal(f"{absolute(name)} is larger than {MAX_READ_BYTES} bytes.")
        return {"base64": base64.b64encode(data).decode("ascii")}
    if op == "readdir":
        if kind != "dir":
            raise Refusal(f"ENOTDIR: not a directory, scandir '{absolute(name)}'")
        return {"entries": tree.entries(name)}
    if op == "mkdir":
        if name not in (".", "notes", "scripts"):
            raise Refusal(WRITE_RULE)
        return {}
    if op == "write":
        content = request.get("content")
        try:
            writable_path(name)
        except ValueError:
            raise Refusal(WRITE_RULE) from None
        old = tree.texts.get(name)
        arguments = {"path": name, "content": content}
        if old is not None:
            arguments["expected_sha256"] = hashlib.sha256(old.encode("utf-8")).hexdigest()
        agent = {k: v for k, v in tree.texts.items() if k.startswith(("notes/", "scripts/"))}
        try:
            return {"written": write_file(tree.root, agent, arguments)}
        except ValueError:
            raise Refusal(WRITE_RULE) from None
    raise Refusal("Unsupported file operation.")
