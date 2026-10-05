"""Identity checks for the historical Mini_Cell artifact bundle."""

import hashlib
import json
from pathlib import Path


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha(path):
    with Path(path).open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def frozen():
    """Return the published historical identity, not a tunable run config."""
    return read(Path(__file__).with_name("freeze.json"))


def verify_assets(root, names):
    expected = frozen()["asset_sha256"]
    for name in names:
        require(sha(root / name) == expected[name], "Asset hash mismatch: " + name)


def sealed_episodes(root):
    """Reject missing, extra, renamed or modified episodes before grading."""
    verify_assets(root, ["collected/complete.json"])
    complete = read(root / "collected/complete.json")
    config = frozen()
    names = {
        f"episodes/{arm}/{pheno}.json"
        for arm in config["arms"]
        for pheno in config["phenotype_ids"]
    }
    require(set(complete["files"]) == names, "Incomplete episode seal")
    require(complete["episodes"] == 150 and complete["responses"] == 900, "Invalid seal")
    observed = {
        p.relative_to(root / "collected").as_posix()
        for p in (root / "collected/episodes").glob("*/*.json")
    }
    require(observed == names, "Missing or extra episode files")
    episodes = []
    for name in sorted(names):
        path = root / "collected" / name
        require(sha(path) == complete["files"][name], "Episode hash mismatch: " + name)
        episode = read(path)
        require(
            name == f"episodes/{episode['arm']}/{episode['pheno']}.json",
            "Episode identity mismatch",
        )
        require(episode["responses"] == 6, "Expected six responses")
        require(
            episode["logical_state_blocks"] == (0 if episode["arm"] == "R" else 120),
            "Wrong STATE budget",
        )
        episodes.append(episode)
    return episodes
