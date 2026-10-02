"""Freeze GO/STRING evidence and build deterministic STATE analog mappings."""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import math
import os
import random
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

EXPERIMENT_ID = "vcc2025-frozen-vc-analog"
GO_BUNDLE_RELEASE = "2026-08-05"
GO_ONTOLOGY_RELEASE = "2026-07-26"
STRING_RELEASE = "12.0"
CONTROL_LABEL = "non-targeting"
K_VALUES = (1, 3, 5)
TAU_VALUES = (0.1, 0.5, 1.0)
RANDOM_SEEDS = tuple(range(1729, 1749))


@dataclass(frozen=True, slots=True)
class EvidenceAsset:
    logical_name: str
    filename: str
    source_url: str
    bytes: int
    sha256: str
    release: str
    acquired_at: str
    license_name: str = "CC BY 4.0"


# Frozen only after byte-complete direct downloads from these exact release URLs.
EVIDENCE_ASSETS = (
    EvidenceAsset(
        logical_name="go_basic_ontology",
        filename="go-basic.obo",
        source_url=("https://release.geneontology.org/2026-08-05/ontology/go-basic.obo"),
        bytes=32_227_785,
        sha256="b08d45b268b8c24ccb2513dbbbc7d4df9f6521c099b413f79eb31e06e0fa3bcc",
        release=GO_BUNDLE_RELEASE,
        acquired_at="2026-08-28T11:49:56.435035784+08:00",
    ),
    EvidenceAsset(
        logical_name="go_human_uniprot_gaf",
        filename="HUMAN-uniprot.gaf.gz",
        source_url=(
            "https://release.geneontology.org/2026-08-05/annotations/gaf/HUMAN-uniprot.gaf.gz"
        ),
        bytes=12_109_254,
        sha256="a0afba19dfb1f8fa996bc1bdcd61fd0c9bd4cf0d2bf2509d09ac86993c0e70a2",
        release=GO_BUNDLE_RELEASE,
        acquired_at="2026-08-28T11:50:16.216148212+08:00",
    ),
    EvidenceAsset(
        logical_name="string_human_links",
        filename="9606.protein.links.v12.0.txt.gz",
        source_url=(
            "https://stringdb-downloads.org/download/protein.links.v12.0/"
            "9606.protein.links.v12.0.txt.gz"
        ),
        bytes=83_164_437,
        sha256="3e22f32572211aa341d5b4bd08d30c32e693e294603202120936872f87719d4f",
        release=STRING_RELEASE,
        acquired_at="2026-08-28T12:37:05.705069473+08:00",
    ),
    EvidenceAsset(
        logical_name="string_human_info",
        filename="9606.protein.info.v12.0.txt.gz",
        source_url=(
            "https://stringdb-downloads.org/download/protein.info.v12.0/"
            "9606.protein.info.v12.0.txt.gz"
        ),
        bytes=1_970_090,
        sha256="144de4b0d98c6a7dfde6ddc2591cf88657f27b989eadff4f501450c3ed1f0f1c",
        release=STRING_RELEASE,
        acquired_at="2026-08-28T12:38:55.375599744+08:00",
    ),
)


@dataclass(frozen=True, slots=True)
class MappingConfig:
    run_dir: Path
    evidence_dir: Path


class MappingError(ValueError):
    """A fail-closed mapping or evidence provenance violation."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def _canonical_digest(value: object) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _write_json_atomic(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _write_jsonl_atomic(path: Path, records: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n")
    os.replace(temporary, path)


def _load_json(path: Path) -> dict[str, object]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise MappingError(f"missing or invalid JSON: {path}") from error
    if not isinstance(value, dict):
        raise MappingError(f"expected JSON object: {path}")
    return value


def _verify_evidence_assets(evidence_dir: Path) -> list[dict[str, object]]:
    if not EVIDENCE_ASSETS:
        raise MappingError("evidence SHA-256 lock has not been populated")
    records: list[dict[str, object]] = []
    for asset in EVIDENCE_ASSETS:
        path = evidence_dir / asset.filename
        if not path.is_file() or path.stat().st_size != asset.bytes:
            raise MappingError(f"evidence asset size mismatch: {asset.logical_name}")
        digest = _sha256(path)
        if digest != asset.sha256:
            raise MappingError(f"evidence asset SHA-256 mismatch: {asset.logical_name}")
        records.append(
            {
                **asdict(asset),
                "local_path": str(path.resolve()),
                "license_url": (
                    "https://geneontology.org/docs/go-citation-policy/"
                    if asset.logical_name.startswith("go_")
                    else "https://string-db.org/cgi/access?footer_active_subpage=licensing"
                ),
            }
        )
    return records


def _register_evidence_assets(run_dir: Path, records: list[dict[str, object]]) -> None:
    acquisition_log = run_dir / "evidence-acquisition-proxy-off.log"
    try:
        log_text = acquisition_log.read_text(encoding="utf-8")
    except OSError as error:
        raise MappingError("evidence acquisition log is missing") from error
    if "[Proxy OFF]" not in log_text:
        raise MappingError("evidence acquisition log does not verify proxy_off")
    manifest_path = run_dir / "assets/asset_manifest.json"
    manifest = _load_json(manifest_path)
    assets = manifest.get("assets")
    if not isinstance(assets, list):
        raise MappingError("asset manifest has no assets list")
    evidence_names = {str(item["logical_name"]) for item in records}
    retained = [
        item
        for item in assets
        if isinstance(item, dict) and item.get("logical_name") not in evidence_names
    ]
    normalized = [
        {
            "logical_name": item["logical_name"],
            "source_uri": item["source_url"],
            "version_or_generation": item["release"],
            "bytes": item["bytes"],
            "sha256": item["sha256"],
            "local_path": item["local_path"],
            "license_or_terms": {
                "status": "verified",
                "identifier": item["license_name"],
                "source": item["license_url"],
            },
            "acquired_at": item["acquired_at"],
        }
        for item in records
    ]
    _write_json_atomic(manifest_path, {"assets": [*retained, *normalized]})
    checksums = run_dir / "assets/checksums.sha256"
    checksum_records = [item for item in [*retained, *normalized] if item.get("sha256")]
    checksums.write_text(
        "".join(f"{item['sha256']}  {item['local_path']}\n" for item in checksum_records),
        encoding="utf-8",
    )
    _write_json_atomic(
        run_dir / "evidence_acquisition_audit.json",
        {
            "schema_version": 1,
            "experiment_id": EXPERIMENT_ID,
            "status": "acquired",
            "access_mode": "proxy_off_child_process_direct_https",
            "started_at": "2026-08-28T11:48:16+08:00",
            "completed_at": max(str(item["acquired_at"]) for item in records),
            "recursive_download": False,
            "asset_count": len(records),
            "source_urls": [item["source_url"] for item in records],
            "curl_flags": [
                "--fail",
                "--location",
                "--show-error",
                "--continue-at",
                "-",
            ],
            "proxy_off_marker_verified": True,
            "log_path": str(acquisition_log.resolve()),
            "log_sha256": _sha256(acquisition_log),
        },
    )


def _verify_go_release(path: Path) -> dict[str, str]:
    headers: dict[str, str] = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line == "\n":
                break
            key, separator, value = line.rstrip().partition(": ")
            if separator:
                headers[key] = value
    version = headers.get("data-version", "")
    if GO_ONTOLOGY_RELEASE not in version:
        raise MappingError(f"GO ontology release mismatch: {version!r}")
    return headers


def _read_go_annotations(
    path: Path, symbols: set[str]
) -> tuple[dict[str, set[str]], dict[str, str]]:
    annotations: dict[str, set[str]] = defaultdict(set)
    headers: dict[str, str] = {}
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            if line.startswith("!"):
                key, separator, value = line[1:].rstrip().partition(": ")
                if separator:
                    headers[key] = value
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 15:
                raise MappingError("GO GAF contains a malformed row")
            symbol, qualifiers, go_id, aspect, taxon = (
                fields[2],
                fields[3],
                fields[4],
                fields[8],
                fields[12],
            )
            if symbol in symbols and aspect == "P" and "NOT" not in qualifiers.split("|"):
                if "taxon:9606" in taxon.split("|"):
                    annotations[symbol].add(go_id)
    go_version = headers.get("go-version", "")
    if GO_ONTOLOGY_RELEASE not in go_version:
        raise MappingError(f"GO annotation ontology version mismatch: {go_version!r}")
    return dict(annotations), headers


def _read_string_identifiers(
    path: Path, symbols: set[str]
) -> tuple[dict[str, str], dict[str, list[str]]]:
    protein_to_symbol: dict[str, str] = {}
    symbol_to_proteins: dict[str, list[str]] = defaultdict(list)
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if reader.fieldnames is None or reader.fieldnames[:2] != [
            "#string_protein_id",
            "preferred_name",
        ]:
            raise MappingError("STRING protein.info header is unrecognized")
        for row in reader:
            protein = row["#string_protein_id"]
            symbol = row["preferred_name"]
            if symbol in symbols:
                protein_to_symbol[protein] = symbol
                symbol_to_proteins[symbol].append(protein)
    return protein_to_symbol, {key: sorted(value) for key, value in symbol_to_proteins.items()}


def _read_string_scores(
    path: Path,
    protein_to_symbol: dict[str, str],
    targets: set[str],
    candidates: set[str],
) -> dict[tuple[str, str], float]:
    scores: dict[tuple[str, str], float] = {}
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        header = handle.readline().strip().split()
        if header != ["protein1", "protein2", "combined_score"]:
            raise MappingError("STRING protein.links header is unrecognized")
        for line in handle:
            fields = line.split()
            if len(fields) != 3:
                raise MappingError("STRING protein.links contains a malformed row")
            left = protein_to_symbol.get(fields[0])
            right = protein_to_symbol.get(fields[1])
            if left is None or right is None or left == right:
                continue
            if not (
                (left in targets and right in candidates)
                or (right in targets and left in candidates)
            ):
                continue
            key = tuple(sorted((left, right)))
            score = int(fields[2]) / 1000.0
            if score < 0 or score > 1:
                raise MappingError("STRING combined score is outside [0, 1000]")
            scores[key] = max(scores.get(key, 0.0), score)
    return scores


def _softmax_weights(scores: list[float], tau: float) -> list[float]:
    scaled = [score / tau for score in scores]
    maximum = max(scaled)
    exponentials = [math.exp(value - maximum) for value in scaled]
    total = sum(exponentials)
    return [value / total for value in exponentials]


def _deterministic_random_order(
    target: str, seed: int, candidates: list[str]
) -> tuple[int, list[str]]:
    seed_material = f"{EXPERIMENT_ID}\0{target}\0{seed}".encode()
    derived_seed = int.from_bytes(hashlib.sha256(seed_material).digest()[:8], "big")
    shuffled = candidates.copy()
    random.Random(derived_seed).shuffle(shuffled)
    return derived_seed, shuffled


def _score_candidates(
    target: str,
    candidates: set[str],
    go_annotations: dict[str, set[str]],
    string_scores: dict[tuple[str, str], float],
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    target_terms = go_annotations.get(target, set())
    scored: list[dict[str, object]] = []
    for analog in sorted(candidates):
        if analog == target:
            scored.append(
                {
                    "analog": analog,
                    "eligible": False,
                    "exclusion": "target_self",
                    "go_bp_jaccard": None,
                    "go_component_present": False,
                    "string_confidence": None,
                    "string_component_present": False,
                    "similarity": None,
                }
            )
            continue
        analog_terms = go_annotations.get(analog, set())
        go_present = bool(target_terms and analog_terms)
        go_score = (
            len(target_terms & analog_terms) / len(target_terms | analog_terms)
            if go_present
            else 0.0
        )
        string_key = tuple(sorted((target, analog)))
        string_present = string_key in string_scores
        string_score = string_scores.get(string_key, 0.0)
        eligible = go_present or string_present
        scored.append(
            {
                "analog": analog,
                "eligible": eligible,
                "exclusion": None if eligible else "no_GO_or_STRING_pair_coverage",
                "go_bp_jaccard": go_score,
                "go_component_present": go_present,
                "string_confidence": string_score,
                "string_component_present": string_present,
                "similarity": 0.5 * go_score + 0.5 * string_score,
            }
        )
    ranked = sorted(
        (item for item in scored if item["eligible"]),
        key=lambda item: (-float(item["similarity"]), str(item["analog"])),
    )
    return scored, ranked


def _target_names(split_manifest: dict[str, object]) -> dict[str, list[str]]:
    splits = split_manifest.get("splits")
    if not isinstance(splits, dict):
        raise MappingError("split manifest has no splits")
    output: dict[str, list[str]] = {}
    for name in ("validation", "test"):
        split = splits.get(name)
        if not isinstance(split, dict) or not isinstance(split.get("targets"), list):
            raise MappingError(f"split manifest has no {name} targets")
        output[name] = [str(item["target_gene"]) for item in split["targets"]]
    return output


def _mapping_protocol() -> dict[str, object]:
    return {
        "schema_version": 1,
        "go_bundle_release": GO_BUNDLE_RELEASE,
        "go_ontology_release": GO_ONTOLOGY_RELEASE,
        "string_release": STRING_RELEASE,
        "similarity_formula": "0.5 * GO-BP Jaccard + 0.5 * STRING combined_score/1000",
        "missing_component_policy": "zero_without_renormalization",
        "candidate_pool": (
            "STATE support intersect VCC gene axis, excluding control and target self"
        ),
        "evidence_eligibility": "at least one non-missing GO pair or direct STRING edge",
        "tie_break": "descending similarity, then ascending HGNC symbol",
        "k_values": list(K_VALUES),
        "tau_values": list(TAU_VALUES),
        "random_seeds": list(RANDOM_SEEDS),
        "primary_validation_metric": "DES",
        "protected_response_access": False,
    }


def _freeze_experiment_protocol(run_dir: Path, protocol: dict[str, object]) -> None:
    path = run_dir / "experiment.yaml"
    experiment = _load_json(path)
    existing = experiment.get("mapping_protocol")
    if existing is not None and existing != protocol:
        raise MappingError("experiment.yaml already contains a different mapping protocol")
    experiment["mapping_protocol"] = protocol
    _write_json_atomic(path, experiment)


def build_mapping(config: MappingConfig) -> int:
    """Build all validation/test analog candidates without protected outcome access."""

    try:
        evidence_records = _verify_evidence_assets(config.evidence_dir)
        _verify_go_release(config.evidence_dir / "go-basic.obo")
        split_manifest = _load_json(config.run_dir / "protocol/split_manifest.json")
        support_manifest = _load_json(
            config.run_dir / "protocol/state_supported_perturbations.json"
        )
        gene_axis = split_manifest.get("gene_axis")
        if not isinstance(gene_axis, dict) or not isinstance(
            gene_axis.get("ordered_identifiers"), list
        ):
            raise MappingError("split manifest has no ordered gene axis")
        genes = {str(item) for item in gene_axis["ordered_identifiers"]}
        supported = support_manifest.get("supported_perturbations")
        if not isinstance(supported, list):
            raise MappingError("STATE support manifest has no perturbation list")
        candidates = (set(map(str, supported)) & genes) - {CONTROL_LABEL}
        targets_by_split = _target_names(split_manifest)
        targets = set(targets_by_split["validation"] + targets_by_split["test"])
        symbols = candidates | targets
        go_annotations, go_headers = _read_go_annotations(
            config.evidence_dir / "HUMAN-uniprot.gaf.gz", symbols
        )
        protein_to_symbol, symbol_to_proteins = _read_string_identifiers(
            config.evidence_dir / "9606.protein.info.v12.0.txt.gz", symbols
        )
        string_scores = _read_string_scores(
            config.evidence_dir / "9606.protein.links.v12.0.txt.gz",
            protein_to_symbol,
            targets,
            candidates,
        )
        protocol = _mapping_protocol()
        _freeze_experiment_protocol(config.run_dir, protocol)
        mapping_records: list[dict[str, object]] = []
        random_records: list[dict[str, object]] = []
        identifier_records = [
            {
                "symbol": symbol,
                "normalization": "exact_HGNC_symbol",
                "in_vcc_gene_axis": symbol in genes,
                "state_supported": symbol in candidates,
                "go_bp_annotation_count": len(go_annotations.get(symbol, set())),
                "string_protein_ids": symbol_to_proteins.get(symbol, []),
            }
            for symbol in sorted(symbols)
        ]
        coverage: dict[str, dict[str, int]] = {}
        for split, split_targets in targets_by_split.items():
            coverage[split] = {"targets": len(split_targets), "targets_with_top5": 0}
            for target in split_targets:
                scored, ranked = _score_candidates(
                    target,
                    candidates,
                    go_annotations,
                    string_scores,
                )
                if len(ranked) < max(K_VALUES):
                    raise MappingError(f"target {target} has fewer than five eligible analogs")
                ranks = {str(item["analog"]): index + 1 for index, item in enumerate(ranked)}
                top = ranked[: max(K_VALUES)]
                weight_lookup: dict[tuple[str, int, float], float] = {}
                for k in K_VALUES:
                    selected = top[:k]
                    for tau in TAU_VALUES:
                        weights = _softmax_weights(
                            [float(item["similarity"]) for item in selected], tau
                        )
                        for item, weight in zip(selected, weights, strict=True):
                            weight_lookup[(str(item["analog"]), k, tau)] = weight
                for item in scored:
                    analog = str(item["analog"])
                    rank = ranks.get(analog)
                    mapping_records.append(
                        {
                            "split": split,
                            "target": target,
                            **item,
                            "rank": rank,
                            "selected_top5": rank is not None and rank <= 5,
                            "weights": {
                                f"k{k}_tau{tau}": weight_lookup.get((analog, k, tau))
                                for k in K_VALUES
                                for tau in TAU_VALUES
                            },
                        }
                    )
                eligible_symbols = [str(item["analog"]) for item in ranked]
                for seed in RANDOM_SEEDS:
                    derived_seed, shuffled = _deterministic_random_order(
                        target, seed, eligible_symbols
                    )
                    random_records.append(
                        {
                            "split": split,
                            "target": target,
                            "seed": seed,
                            "derived_seed": derived_seed,
                            "candidate_pool_sha256": _canonical_digest(eligible_symbols),
                            "selections": {f"k{k}": shuffled[:k] for k in K_VALUES},
                        }
                    )
                coverage[split]["targets_with_top5"] += 1
        methods_dir = config.run_dir / "methods"
        _write_jsonl_atomic(methods_dir / "analog_map.jsonl", mapping_records)
        _write_jsonl_atomic(methods_dir / "random_analog_sets.jsonl", random_records)
        _write_jsonl_atomic(methods_dir / "identifier_mapping.jsonl", identifier_records)
        mapping_manifest = {
            "schema_version": 1,
            "experiment_id": EXPERIMENT_ID,
            "protocol": protocol,
            "evidence_assets": evidence_records,
            "go_annotation_headers": go_headers,
            "candidate_pool_count": len(candidates),
            "candidate_pool_sha256": _canonical_digest(sorted(candidates)),
            "target_count": len(targets),
            "coverage": coverage,
            "analog_map_sha256": _sha256(methods_dir / "analog_map.jsonl"),
            "random_analog_sets_sha256": _sha256(methods_dir / "random_analog_sets.jsonl"),
            "identifier_mapping_sha256": _sha256(methods_dir / "identifier_mapping.jsonl"),
            "protected_response_access": False,
        }
        _write_json_atomic(methods_dir / "mapping_manifest.json", mapping_manifest)
        _register_evidence_assets(config.run_dir, evidence_records)
        _write_json_atomic(
            methods_dir / "mapping_audit.json",
            {
                "schema_version": 1,
                "status": "passed",
                "blockers": [],
                "mapping_manifest_sha256": _sha256(methods_dir / "mapping_manifest.json"),
            },
        )
    except (KeyError, OSError, MappingError, ValueError) as error:
        _write_json_atomic(
            config.run_dir / "methods/mapping_audit.json",
            {
                "schema_version": 1,
                "status": "engineering_blocked",
                "blockers": [f"{type(error).__name__}:{error}"],
            },
        )
        return 2
    return 0
