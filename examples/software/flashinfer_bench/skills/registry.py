"""Fetch explicit upstream gitlinks without rewriting skills or global Pi settings."""

import argparse
import json
import subprocess
from pathlib import Path

LOCK = Path(__file__).with_name("skills.lock.json")


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()


def verify(root):
    paths = []
    for spec in json.loads(LOCK.read_text())["skills"]:
        path = Path(root).resolve() / spec["name"]
        if git(path, "rev-parse", "HEAD") != spec["revision"]:
            raise ValueError(f"Wrong skill revision: {path}")
        if git(path, "status", "--porcelain", "--untracked-files=all"):
            raise ValueError(f"Modified skill checkout: {path}")
        if not (path / "SKILL.md").is_file():
            raise ValueError(f"Missing SKILL.md: {path}")
        paths.append(path)
    return paths


def install(root):
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    for spec in json.loads(LOCK.read_text())["skills"]:
        path = root / spec["name"]
        if not path.exists():
            path.mkdir()
            git(path, "init")
            git(path, "remote", "add", "origin", spec["repository"])
            git(path, "fetch", "--depth=1", "origin", spec["revision"])
            git(path, "checkout", "--detach", "FETCH_HEAD")
    return verify(root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    for path in (verify if args.verify_only else install)(args.root):
        print(path)


if __name__ == "__main__":
    main()
