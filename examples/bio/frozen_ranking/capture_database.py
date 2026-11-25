"""Capture public K562 database responses and freeze the original feature representation."""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import yaml
from sklearn.feature_extraction.text import HashingVectorizer

from alphaapollo.domains.bio.tools.database_retrieval import (
    DatabaseRetrievalConfig,
    DatabaseRetrieveInput,
    DatabaseRetriever,
)
from alphaapollo.domains.bio.tools.retrieval_http import RetrievalUnavailable

from .config import sha256
from .public_inputs import k562_genes, load_k562_splits

_RECIPE = Path(__file__).resolve().parents[3] / "docs/domains/bio/references/weighted-workflow.yaml"
_EXCLUDED = re.compile(
    r"perturb[ -]?hd|35688146|10\.1016/j\.cell\.2022\.05\.013|"
    r"mapping information.rich genotype.phenotype landscapes",
    re.IGNORECASE,
)


def _journal(path: Path, genes: list[str], source: str) -> list[dict]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    if [row["candidate_id"] for row in rows] != genes[: len(rows)] or any(
        row["source"] != source for row in rows
    ):
        raise ValueError(f"{path} does not match the ordered {source} capture axis")
    return rows


def _retrieve(retriever: DatabaseRetriever, gene: str) -> dict:
    try:
        response = retriever.retrieve(DatabaseRetrieveInput(candidate_ids=[gene]))
        (row,) = response["results"]
    except RetrievalUnavailable as failure:
        (row,) = failure.details["results"]
    return row


def _capture_provider(
    source: str, genes: list[str], path: Path, config: DatabaseRetrievalConfig
) -> list[dict]:
    if not genes:
        return []
    retriever = DatabaseRetriever(config, [source])
    rows = _journal(path, genes, source)
    with path.open("a", encoding="utf-8") as stream:
        for gene in genes[len(rows) :]:
            row = _retrieve(retriever, gene)
            stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
            rows.append(row)
            if len(rows) % 100 == 0:
                print(f"{source} {len(rows)}/{len(genes)} genes", flush=True)
    return rows


def _transient(row: dict) -> bool:
    error = row.get("error", "")
    return row["status"] == "unavailable" and (
        error
        in {
            "http_429",
            "provider_cooldown",
            "network_error",
            "invalid_provider_response",
            "invalid_json_response",
            "invalid_compressed_response",
        }
        or re.fullmatch(r"http_5[0-9]{2}", error) is not None
    )


def encode_database_features(
    genes: list[str], tables: dict[str, list[dict]], encoder_settings: dict
) -> tuple[np.ndarray, np.ndarray, list[str], int]:
    """Preserve the original record order, exclusion, text hashing and quality blocks."""
    documents, quality, availability = [], [], []
    excluded = 0
    for index in range(len(genes)):
        text, matched, counts, missing = [], [], [], []
        for source, rows in tables.items():
            result = rows[index]
            kept = []
            for record in result.get("records", []):
                raw = json.dumps(record, sort_keys=True, ensure_ascii=False)
                if _EXCLUDED.search(raw):
                    excluded += 1
                else:
                    kept.append(f"{source} {raw}")
            text.extend(kept)
            matched.append(float(bool(kept)))
            counts.append(float(np.log1p(len(kept))))
            missing.append(float(result["status"] == "unavailable"))
        documents.append("\n".join(text))
        quality.append(matched + counts + missing)
        availability.append(not all(missing))
    encoder = HashingVectorizer(**encoder_settings)
    hashed = encoder.transform(documents).toarray().astype(np.float32)
    features = np.column_stack([hashed, np.asarray(quality, dtype=np.float32)])
    feature_ids = [f"hashingvectorizer:{index}" for index in range(encoder.n_features)]
    feature_ids.extend(
        f"{block}:{source}"
        for block in ("has_curated_record", "log1p_curated_record_count", "provider_unavailable")
        for source in tables
    )
    return features, np.asarray(availability), feature_ids, excluded


def capture(split_dir: Path, out: Path, *, resume: bool = False) -> Path:
    splits = load_k562_splits(split_dir)
    genes = k562_genes(splits)
    recipe = yaml.safe_load(_RECIPE.read_text(encoding="utf-8"))["sources"]["database"]
    sources = recipe["providers"]
    acquisition = recipe["acquisition"]
    encoder = {key: value for key, value in recipe["text_encoder"].items() if key != "type"}
    encoder["ngram_range"] = tuple(encoder["ngram_range"])
    config = DatabaseRetrievalConfig(
        cache_dir=str(out / "http-cache"),
        max_attempts=acquisition["http_attempts_per_retrieval"],
        sources={
            source: {
                "requests_per_second": acquisition["first_pass_requests_per_second_per_provider"]
            }
            for source in sources
        },
    )
    identity = {
        "kind": "public-database-regeneration",
        "genes": genes,
        "sources": sources,
        "split_digests": {name: manifest.digest for name, manifest in splits.items()},
        "recipe_sha256": sha256(_RECIPE),
        "scikit_learn": version("scikit-learn"),
    }
    producer_sha256 = sha256(Path(__file__))
    identity_path = out / "capture.json"
    if resume:
        original = json.loads(identity_path.read_text(encoding="utf-8"))
        # Journal compatibility depends on the capture inputs, including the ordered genes.
        # A retry fix can finish an existing journal without changing those inputs.
        if any(original.get(key) != value for key, value in identity.items()):
            raise ValueError("The capture inputs differ from this output directory")
    else:
        out.mkdir(parents=True)
        receipt = {**identity, "producer_sha256": producer_sha256}
        identity_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")

    with ThreadPoolExecutor(max_workers=len(sources)) as workers:
        captures = {
            source: workers.submit(
                _capture_provider, source, genes, out / f"{source}.jsonl", config
            )
            for source in sources
        }
        tables = {source: worker.result() for source, worker in captures.items()}
    pending = {
        source: [row["candidate_id"] for row in rows if _transient(row)]
        for source, rows in tables.items()
    }
    if any(pending.values()):
        if not any(out.glob("*-followup.jsonl")):
            time.sleep(acquisition["followup_initial_cooldown_seconds"])
        followup_config = config.model_copy(
            update={
                "max_retry_delay_s": 60.0,
                "sources": {
                    source: settings.model_copy(
                        update={
                            "requests_per_second": acquisition[
                                "followup_requests_per_second_per_provider"
                            ]
                        }
                    )
                    for source, settings in config.sources.items()
                },
            }
        )
        for source, affected in pending.items():
            path = out / f"{source}-followup.jsonl"
            retried = _capture_provider(source, affected, path, followup_config)
            by_gene = {row["candidate_id"]: row for row in retried}
            tables[source] = [by_gene.get(row["candidate_id"], row) for row in tables[source]]

    counts = {source: Counter(row["status"] for row in rows) for source, rows in tables.items()}
    features, available, feature_ids, excluded = encode_database_features(genes, tables, encoder)
    if not available.any():
        raise RuntimeError(
            "All public database queries were unavailable. See the per-provider journals."
        )
    if features.shape[1] != recipe["feature_width"]:
        raise ValueError("Public database feature width differs from the recipe")
    destination = out / "database-features.npz"
    with TemporaryDirectory(dir=out) as stage:
        staged = Path(stage) / destination.name
        np.savez_compressed(
            staged, genes=genes, feature_ids=feature_ids, features=features, available=available
        )
        staged.replace(destination)
    (out / "completion.json").write_text(
        json.dumps(
            {
                "feature_sha256": sha256(destination),
                "producer_sha256": producer_sha256,
                "status_counts": counts,
                "provider_journal_sha256": {
                    path.name: sha256(path) for path in sorted(out.glob("*.jsonl"))
                },
                "excluded_records": excluded,
                "test_outcomes_read": False,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    print(capture(args.split_dir, args.out, resume=args.resume))


if __name__ == "__main__":
    main()
