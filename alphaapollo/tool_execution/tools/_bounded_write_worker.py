"""Fixed JSON file operations; agent-authored text is never executed."""

import hashlib
import json
import os
import re
import runpy
import stat
import sys
import uuid

MAX_WRITE_BYTES = 16384
# 16 KiB may expand sixfold as JSON control escapes. Include all 32
# path/hash entries and the envelope, staying below Linux's 128-KiB argv cap.
MAX_REQUEST_BYTES = 114688
MAX_WRITTEN_FILES = 32
MAX_WRITTEN_BYTES = 262144
_BASENAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}\Z")


def writable_path(path):
    if not isinstance(path, str):
        raise ValueError("write path must be text")
    parts = path.split("/")
    if len(parts) != 2 or parts[0] not in {"notes", "scripts"} or not _BASENAME.fullmatch(parts[1]):
        raise ValueError("write requires notes/name or scripts/name")
    return parts


def inventory(root, expected, read_registered):
    if not isinstance(expected, dict) or len(expected) > MAX_WRITTEN_FILES:
        raise ValueError("invalid workspace inventory")
    found, total = {}, 0
    for directory in ("notes", "scripts"):
        child = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=root)
        try:
            names = os.listdir(child)
            if len(names) > MAX_WRITTEN_FILES:
                raise ValueError("workspace file quota exceeded")
            for name in names:
                path = directory + "/" + name
                writable_path(path)
                info = os.stat(name, dir_fd=child, follow_symlinks=False)
                if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                    raise ValueError("workspace contains an unapproved file type or hard link")
                data = read_registered(root, path)
                total += len(data)
                if total > MAX_WRITTEN_BYTES or hashlib.sha256(data).hexdigest() != expected.get(
                    path
                ):
                    raise ValueError("workspace inventory identity or quota changed")
                found[path] = data.decode("utf-8")
        finally:
            os.close(child)
    if set(found) != set(expected) or len(found) > MAX_WRITTEN_FILES:
        raise ValueError("workspace inventory changed")
    return found


def write_file(root, files, arguments):
    if not isinstance(arguments, dict) or set(arguments) - {"path", "content", "expected_sha256"}:
        raise ValueError("invalid write arguments")
    directory, name = writable_path(arguments.get("path"))
    content = arguments.get("content")
    if (
        not isinstance(content, str)
        or len(content) > MAX_WRITE_BYTES
        or len(content.encode("utf-8")) > MAX_WRITE_BYTES
    ):
        raise ValueError("write content exceeds its bound")
    path = arguments["path"]
    old = files.get(path)
    expected = arguments.get("expected_sha256")
    if old is None:
        if expected is not None:
            raise ValueError("create must not claim an existing file")
    elif expected != hashlib.sha256(old.encode("utf-8")).hexdigest():
        raise ValueError("replace requires the current file SHA-256")
    next_files = {**files, path: content}
    if (
        len(next_files) > MAX_WRITTEN_FILES
        or sum(len(v.encode("utf-8")) for v in next_files.values()) > MAX_WRITTEN_BYTES
    ):
        raise ValueError("workspace file or byte quota exceeded")
    parent = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=root)
    temporary = ".apollo-write-" + uuid.uuid4().hex
    try:
        try:
            existing = os.stat(name, dir_fd=parent, follow_symlinks=False)
        except FileNotFoundError:
            existing = None
        if (
            (existing is None) != (old is None)
            or existing is not None
            and (not stat.S_ISREG(existing.st_mode) or existing.st_nlink != 1)
        ):
            raise ValueError("write destination changed")
        fd = os.open(
            temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=parent
        )
        with os.fdopen(fd, "wb") as stream:
            stream.write(content.encode("utf-8"))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, name, src_dir_fd=parent, dst_dir_fd=parent)
        os.fsync(parent)
    finally:
        try:
            os.unlink(temporary, dir_fd=parent)
        except FileNotFoundError:
            pass
        os.close(parent)
    return {
        "path": path,
        "bytes": len(content.encode("utf-8")),
        "sha256": hashlib.sha256(content.encode("utf-8")).hexdigest(),
    }


def main():
    core = runpy.run_path("/opt/readonly-core.py")
    facts = core["kernel_facts"](writable=True, process_limit=False)
    with open("/proc/self/mountinfo") as handle:
        mounts = {p[4]: p[5].split(",") for p in (line.split() for line in handle)}
    if not {"ro", "noexec", "nodev", "nosuid"}.issubset(mounts.get("/workspace/robokit", ())):
        raise ValueError("public robokit must remain read-only")
    facts["robokit_readonly_noexec_nodev_nosuid"] = True
    if len(sys.argv) != 2 or len(sys.argv[1].encode("utf-8")) > MAX_REQUEST_BYTES:
        raise ValueError("invalid fixed write protocol")
    request = json.loads(sys.argv[1])
    if not isinstance(request, dict) or set(request) != {"tool", "arguments", "written"}:
        raise ValueError("invalid fixed write protocol")
    with open("/opt/workspace-manifest.json") as handle:
        manifest = json.load(handle)
    if not isinstance(manifest, dict) or not 1 <= len(manifest) <= 32:
        raise ValueError("invalid public manifest")
    public, total = {}, 0
    kit = os.open("/workspace/robokit", os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    root = os.open("/workspace", os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        for name, digest in sorted(manifest.items()):
            if not name.startswith("robokit/") or core["normalized_path"](name) != name:
                raise ValueError("invalid public manifest path")
            data = core["read_registered"](kit, name[len("robokit/") :])
            total += len(data)
            if total > 262144 or hashlib.sha256(data).hexdigest() != digest:
                raise ValueError("public robokit identity changed")
            public[name] = data.decode("utf-8")
        files = inventory(root, request["written"], core["read_registered"])
        if request["tool"] == "write":
            result = write_file(root, files, request["arguments"])
            output = json.dumps(result, sort_keys=True)
        else:
            output = core["execute"]({**public, **files}, request["tool"], request["arguments"])
        print(json.dumps({"stdout": output, "kernel_facts": facts}, ensure_ascii=True))
    finally:
        os.close(root)
        os.close(kit)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        print(json.dumps({"error": "Bounded workspace operation was refused."}))
        raise SystemExit(1) from None
