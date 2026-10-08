"""Verify executable inputs, canonical TRAIN context and all purchased artifacts."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


def canonical_assets(assets):
    from examples.bio.minicell.assets import frozen, verify_assets

    names = [f"assets/prompts/{p}.txt" for p in frozen()["phenotype_ids"]]
    # verify_assets takes the historical bundle root, not its assets/ subdirectory.
    verify_assets(Path(assets).parent, names)


def canonical_bank_prompts(bank, assets):
    from examples.bio.minicell.assets import frozen

    canonical_assets(assets)
    for phenotype in frozen()["phenotype_ids"]:
        text = (Path(assets) / "prompts" / f"{phenotype}.txt").read_text(encoding="utf-8")
        expected = text[: text.rindex("Return ONLY a CSV")].rstrip()
        if bank.prompts[phenotype] != expected:
            raise ValueError(f"exported TRAIN context differs: {phenotype}")


def canonical_train(train, assets):
    """Check rendered TRAIN evidence while retaining the frozen order of exact ties."""
    from collections import Counter

    from examples.bio.minicell.assets import frozen, require
    from examples.bio.minicell.prompts import build_prompt

    canonical_assets(assets)
    reordered = []
    for phenotype, expected in frozen()["prompt_text_sha256"].items():
        subset = train[train.pheno == phenotype]
        generated = build_prompt(subset, phenotype)
        original = (Path(assets) / "prompts" / f"{phenotype}.txt").read_text(encoding="utf-8")
        require(
            hashlib.sha256(original.encode()).hexdigest() == expected, "canonical prompt changed"
        )
        if hashlib.sha256(generated.encode()).hexdigest() == expected:
            continue
        before, table = original.split("gene,effect_size,is_hit\n", 1)
        rows, after = table.split("\n\n", 1)
        new_before, new_table = generated.split("gene,effect_size,is_hit\n", 1)
        new_rows, new_after = new_table.split("\n\n", 1)
        effects = subset.set_index("pert").mean_diff
        values = [float(effects[line.split(",")[0]]) for line in rows.splitlines()]
        require(
            before == new_before
            and after == new_after
            and Counter(rows.splitlines()) == Counter(new_rows.splitlines())
            and all(a >= b for a, b in zip(values, values[1:], strict=False)),
            f"TRAIN export differs from canonical evidence: {phenotype}",
        )
        # Quicksort tie order can differ across NumPy versions. No prompt is rewritten.
        reordered.append(phenotype)
    return {
        "verified_phenotypes": len(frozen()["prompt_text_sha256"]),
        "exact_tie_order_differences": reordered,
    }


def audit_episode(root, *, sealed=False):
    from alphaapollo.common.artifacts.schemas import ArtifactRef
    from alphaapollo.common.execution import ArtifactStore
    from examples.bio.minicell.allocation.config import read
    from examples.bio.minicell.assets import sha

    root = Path(root).resolve()
    if sealed and not (root / "seal.json").is_file():
        raise ValueError(f"episode is not sealed: {root}")
    if (root / "seal.json").exists():
        seal = read(root / "seal.json")
        required = {"identity.json", "predictions.json", "ledger.json", "journal.json"}
        if not required <= set(seal["files"]):
            raise ValueError("episode seal omits required records")
        for relative, expected in seal["files"].items():
            path = (root / relative).resolve()
            if not path.is_relative_to(root) or not path.is_file() or sha(path) != expected:
                raise ValueError(f"sealed episode changed: {relative}")
    responses = sorted((root / "tools").glob("*/response.json"))
    if (root / "seal.json").exists() and not {
        p.relative_to(root).as_posix() for p in responses
    } <= set(seal["files"]):
        raise ValueError("episode seal omits tool responses")
    refs = {}
    if responses and not (root / "artifacts").is_dir():
        raise ValueError("purchased artifact store is missing")
    store = ArtifactStore(root / "artifacts") if responses else None
    for response in responses:
        for value in read(response)["artifacts"]:
            ref = ArtifactRef.model_validate(value)
            if ref.id in refs and refs[ref.id] != value:
                raise ValueError("conflicting artifact identities")
            blob = root / "artifacts" / ref.id[:2] / ref.id
            if not blob.resolve().is_relative_to(root / "artifacts"):
                raise ValueError("artifact escapes its episode store")
            store.verify(ref)
            refs[ref.id] = value
    return {"root": str(root), "artifacts": refs, "tool_responses": len(responses)}


def audit_collection(config, collection, run_root=None):
    from examples.bio.minicell.allocation.config import read
    from examples.bio.minicell.allocation.report import read_collection
    from examples.bio.minicell.assets import sha

    batch = read_collection(collection)
    if batch["config_sha256"] != config.identity():
        raise ValueError("collection config differs")
    if run_root is None:
        run_root = batch.get("run_root")
    audits = []
    for record in batch["records"]:
        if record["status"] != "complete":
            continue
        stage = "main" if "reused_from" in record else batch["stage"]
        root = (
            Path(record["evidence_root"])
            if "evidence_root" in record
            else (
                Path(run_root)
                / stage
                / "runs"
                / record["arm"]
                / str(record["repeat"])
                / record["phenotype"]
            )
        )
        item = audit_episode(root, sealed=True)
        if (
            sha(root / "seal.json") != record["seal_sha256"]
            or read(root / "predictions.json") != record["result"]
        ):
            raise ValueError("collection no longer matches its source episode")
        audits.append(item)
    stages = {batch["stage"]}
    if any("reused_from" in r for r in batch["records"]):
        stages.add("main")
    queues = batch.get("provider_queues")
    if queues is None:
        queues = {s: str(Path(run_root) / s / "queue") for s in stages} if run_root else {}
    for record in batch["records"]:
        stage = "main" if "reused_from" in record else batch["stage"]
        if (
            record["status"] == "complete"
            and record["arm"] not in {"F", "G"}
            and stage not in queues
        ):
            raise ValueError("agent collection requires its provider queue path")
    transcripts = {
        s: audit_provider_queue(config, Path(queues[s])) for s in sorted(stages) if s in queues
    }
    from .config import digest

    for item in audits:
        episode = Path(item["root"])
        identity = read(episode / "identity.json")
        stage = (
            "main"
            if any(
                r.get("evidence_root") == str(episode) and "reused_from" in r
                for r in batch["records"]
            )
            else batch["stage"]
        )
        for exchange in (episode / "rounds").glob("*/exchanges/*/response.json"):
            index, turn = exchange.parents[2].name, exchange.parent.name
            queue_path = Path(queues[stage]) / f"{digest(identity)}-{index}-{turn}"
            if any(
                read(exchange.with_name(name)) != read(queue_path / name)
                for name in ("request.json", "response.json")
            ):
                raise ValueError("episode exchange differs from its provider queue")
    return {
        "collection_sha256": sha(collection),
        "verified_episodes": len(audits),
        "episodes": audits,
        "provider_transcripts": transcripts,
    }


def audit_provider_queue(config, queue):
    """Bind original provider streams and durable queue receipts to their requests."""
    from examples.bio.minicell.allocation.config import read
    from examples.bio.minicell.allocation.transport import usage
    from examples.bio.minicell.assets import sha

    queue = Path(queue)
    if (queue / "identity.json").exists() and read(queue / "identity.json") != {
        "config_sha256": config.identity()
    }:
        raise ValueError("provider queue config changed")
    requests = {p.parent.name: p for p in queue.glob("*/request.json")}
    digests = {
        name: hashlib.sha256(json.dumps(read(p), sort_keys=True).encode()).hexdigest()
        for name, p in requests.items()
    }
    streams = {}
    for meta in sorted((queue / "provider-streams").glob("*.json")):
        value = read(meta)
        raw = meta.with_suffix(".sse")
        if value["stream_sha256"] != sha(raw) or value["request_sha256"] not in digests.values():
            raise ValueError("provider stream changed or does not match a request")
        streams[meta.name] = {"metadata_sha256": sha(meta), **value}
    receipts = {}
    for name, request in sorted(requests.items()):
        files = {"request.json": sha(request)}
        for filename in ("started.json", "response.json", "failure.json"):
            path = request.with_name(filename)
            if path.exists():
                files[filename] = sha(path)
        if "started.json" in files and not any(
            v["request_sha256"] == digests[name] for v in streams.values()
        ):
            raise ValueError("started provider request has no auditable stream")
        if "response.json" in files:
            from .transport import parse_stream

            matching = [
                key for key, value in streams.items() if value["request_sha256"] == digests[name]
            ]
            if len(matching) != 1:
                raise ValueError("provider response requires exactly one original stream")
            raw = queue / "provider-streams" / Path(matching[0]).with_suffix(".sse")
            with raw.open("rb") as stream:
                parsed = parse_stream(
                    (line.rstrip(b"\r\n") for line in stream),
                    model=config.planner.model,
                    provider_identity=config.planner.provider_identity,
                    timeout_s=config.planner.timeout_s,
                )
            if parsed != read(request.with_name("response.json")):
                raise ValueError("provider receipt differs from original stream")
        receipts[name] = files
    return {"streams": streams, "receipts": receipts, "usage": usage(queue, config)}
