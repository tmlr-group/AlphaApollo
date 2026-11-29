"""Freeze public evidence before an allocation run; never accepts TEST labels."""

import hashlib
from pathlib import Path

from alphaapollo.domains.bio.tools.database_retrieval import (
    DatabaseRetrieveInput,
    DatabaseRetriever,
    preflight_databases,
)
from alphaapollo.domains.bio.tools.database_sources import query_database
from alphaapollo.domains.bio.tools.retrieval_http import RetrievalUnavailable
from alphaapollo.prompts import prompt_resource
from examples.bio.minicell.assets import frozen, require, sha

from .config import Config, read, save


def configure(
    *,
    bank,
    selection,
    gmt,
    image,
    retrieval_config,
    preparation,
    model,
    provider,
    total_tokens,
    request_tokens,
    output,
    reasoning_effort="medium",
):
    """Resolve one portable command's inputs into the strict experiment config."""
    bank = Path(bank)
    manifest = read(bank / "manifest.json")
    require(not manifest["synthetic"], "real configuration requires the audited STATE bank")
    require(
        sha(gmt) == "27e48f776cda235ad5b63acaecc3136853ee79c6447d883ce2b070a4d2d47b75",
        "Hallmark reference differs from the pinned source",
    )
    universe = manifest["source_gene_ids"]
    sets = {}
    for line in Path(gmt).read_text().splitlines():
        name, _source, *genes = line.split("\t")
        overlap = sorted(set(genes) & set(universe))
        if overlap:
            sets[name] = overlap
    pilot = read(selection)
    require(pilot["test_labels_read"] is False, "pilot receipt must be TRAIN-only")
    database = read(preparation)
    retrieval = read(retrieval_config)
    retrieval["mode"] = "replay"
    require(
        sha(Path(retrieval["cache_dir"]) / "retrieval.sqlite3") == database["snapshot_sha256"],
        "prepared database snapshot changed",
    )
    cfg = Config(
        bank_manifest_sha256=sha(bank / "manifest.json"),
        prompt_sha256=hashlib.sha256(
            prompt_resource("domains.bio.minicell.allocation", suffix=".txt").read_bytes()
        ).hexdigest(),
        pilot_phenotypes=pilot["phenotypes"],
        pilot_selection_sha256=sha(selection),
        planner={
            "model": model,
            "reasoning_effort": reasoning_effort,
            "provider_identity": provider,
            "max_total_tokens": total_tokens,
            "max_request_tokens": request_tokens,
        },
        analysis={
            "image": image,
            "candidate_column": "gene",
            "cell_context_column": "cell_line",
            "control_label": "non-targeting",
            "pathway_profile": {
                "revision": "msigdb-h-all-2023.1-Hs-sha256-" + sha(gmt),
                "gene_sets": sets,
                "universe_gene_ids": universe,
            },
        },
        retrieval=retrieval,
        active_database_sources=database["active_sources"],
        retrieval_snapshot_sha256=database["snapshot_sha256"],
    )
    require(not Path(output).exists(), "resolved config already exists")
    save(output, cfg.model_dump(mode="json"))
    return {
        "config_sha256": cfg.identity(),
        "pathway_sets": len(sets),
        "active_sources": cfg.active_database_sources,
    }


class FrozenRetriever(DatabaseRetriever):
    """The study caches one fixed query shape per candidate and source."""

    def retrieve(self, request):
        require(request.max_records_per_candidate == 5, "this study freezes the record limit at 5")
        return super().retrieve(request)


def warm_cache(config, output):
    require(config.mode == "live", "cache preparation requires an explicit live configuration")
    output = Path(output)
    require(not output.exists(), "use a new preparation receipt path")
    probe = preflight_databases(config, output.with_suffix(".probe.json"))
    coverage = []
    for source in probe["active_sources"]:
        client = config.client()
        for candidate in frozen()["candidate_ids"]:
            try:
                rows, receipts = query_database(
                    client,
                    source,
                    candidate,
                    species=config.species,
                    limit=5,
                    rate=config.sources[source].requests_per_second,
                    api_key_env=config.sources[source].api_key_env,
                )
                coverage.append(
                    {
                        "source": source,
                        "candidate": candidate,
                        "status": "matched" if rows else "no_match",
                        "requests": receipts,
                    }
                )
            except RetrievalUnavailable as error:
                coverage.append(
                    {
                        "source": source,
                        "candidate": candidate,
                        "status": "unavailable",
                        "reason": str(error),
                    }
                )
            save(output.with_suffix(".progress.json"), coverage)
    active = [
        s
        for s in probe["active_sources"]
        if all(r["status"] != "unavailable" for r in coverage if r["source"] == s)
    ]
    result = {
        "probe": probe,
        "coverage": coverage,
        "active_sources": active,
        "record_limit": 5,
        "snapshot_sha256": sha(Path(config.cache_dir) / "retrieval.sqlite3"),
    }
    save(output, result)
    require(
        bool(active), "no database has complete candidate coverage; inspect preparation receipts"
    )
    return result


def check(config, bank, selection):
    require(sha(bank.root / "manifest.json") == config.bank_manifest_sha256, "bank/config mismatch")
    require(
        hashlib.sha256(
            prompt_resource("domains.bio.minicell.allocation", suffix=".txt").read_bytes()
        ).hexdigest()
        == config.prompt_sha256,
        "instruction changed",
    )
    require(sha(selection) == config.pilot_selection_sha256, "pilot selection changed")
    selected = read(selection)
    require(
        selected["phenotypes"] == config.pilot_phenotypes and selected["test_labels_read"] is False,
        "pilot selection differs from TRAIN-only receipt",
    )
    replay_rows = 0
    if config.retrieval:
        snapshot = Path(config.retrieval.cache_dir) / "retrieval.sqlite3"
        require(sha(snapshot) == config.retrieval_snapshot_sha256, "database snapshot changed")
        retriever = FrozenRetriever(config.retrieval, config.active_database_sources)
        for candidate in bank.ids:
            result = retriever.retrieve(DatabaseRetrieveInput(candidate_ids=[candidate]))
            require(
                all(r["status"] != "unavailable" for r in result["results"]),
                "incomplete replay coverage",
            )
            replay_rows += len(result["results"])
        require(
            sha(snapshot) == config.retrieval_snapshot_sha256, "replay modified database snapshot"
        )
    return {
        "status": "inputs_verified",
        "config_sha256": config.identity(),
        "synthetic": bank.manifest["synthetic"],
        "offline_database_queries": replay_rows,
        "note": "Live provider and analysis runtime require separate smoke receipts",
    }
