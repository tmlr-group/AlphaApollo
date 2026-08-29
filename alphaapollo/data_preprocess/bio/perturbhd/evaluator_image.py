"""Build and verify one digest-pinned protected PerturbHD evaluator image."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import tempfile
from pathlib import Path

import alphaapollo.common.grader.bio.image_entrypoint as image_entrypoint
import alphaapollo.common.grader.bio.metrics as metrics
import alphaapollo.common.grader.bio.models as models
from alphaapollo.common.grader.bio import (
    PodmanEvaluationSandbox,
    RankingRow,
    RankingSubmission,
    run_aggregate,
)
from alphaapollo.common.grader.bio.image_entrypoint import evaluate_request
from alphaapollo.data_preprocess.io import commit_directory

from .contracts import (
    PerturbHDCandidateIndex,
    PerturbHDEvaluatorBinding,
    PerturbHDEvaluatorBuildManifest,
    PerturbHDEvaluatorImageReport,
    PerturbHDTaskContract,
    file_digest,
    load_contract,
)
from .reconstruct import write_json_atomic

_IMAGE_REFERENCE = re.compile(r"^[^\s@]+@sha256:[0-9a-f]{64}$")
_IMAGE_NAME = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9./:_-]*$")
_LABELS = {
    "org.alphaapollo.perturbhd.unit-id",
    "org.alphaapollo.perturbhd.evaluator-contract-digest",
    "org.alphaapollo.perturbhd.evaluator-build-manifest-digest",
    "org.alphaapollo.perturbhd.grader-bundle-digest",
}


def build_evaluator_image(
    unit_root: Path,
    *,
    base_image: str,
    base_image_license_id: str,
    image_name: str,
    output_root: Path,
    podman: str = "podman",
) -> PerturbHDEvaluatorImageReport:
    """Seal one validated private label bundle into an immutable local OCI image."""

    if _IMAGE_REFERENCE.fullmatch(base_image) is None:
        raise ValueError("base evaluator image must be pinned by sha256")
    if not base_image_license_id.strip():
        raise ValueError("base evaluator image license must be declared")
    if _IMAGE_NAME.fullmatch(image_name) is None or "@" in image_name:
        raise ValueError("evaluator image name is invalid")
    unit_root = Path(unit_root).expanduser().resolve()
    output_root = Path(output_root).expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    contract = load_contract(unit_root / "public" / "task_contract.json", PerturbHDTaskContract)
    index = load_contract(unit_root / "public" / "candidate_index.json", PerturbHDCandidateIndex)
    build_manifest = load_contract(
        unit_root / "private" / "evaluator_build_manifest.json",
        PerturbHDEvaluatorBuildManifest,
    )
    if (
        contract.digest != build_manifest.task_contract_digest
        or index.digest != build_manifest.candidate_index_digest
        or contract.evaluator_contract_digest != build_manifest.evaluator_contract_digest
        or contract.unit_id != index.unit_id
        or contract.unit_id != build_manifest.unit_id
    ):
        raise ValueError("evaluator build inputs do not agree")
    labels_path = unit_root / "private" / "labels.parquet"
    if file_digest(labels_path) != build_manifest.labels_digest:
        raise ValueError("protected labels do not match the evaluator build manifest")
    bundle = _protected_bundle(labels_path, contract, index)
    context = Path(tempfile.mkdtemp(prefix=".perturbhd-image-", dir=output_root))
    generation: Path | None = None
    binding: PerturbHDEvaluatorBinding | None = None
    try:
        generation = Path(tempfile.mkdtemp(prefix=".perturbhd-image-report-", dir=output_root))
        grader_bundle_digest = _stage_canonical_grader(context)
        write_json_atomic(context / "evaluator-bundle.json", bundle)
        (context / "evaluate").write_text(
            "#!/usr/local/bin/python\n"
            "from alphaapollo.common.grader.bio.image_entrypoint import main\n"
            "raise SystemExit(main())\n",
            encoding="utf-8",
        )
        (context / "Containerfile").write_text(
            _containerfile(
                base_image,
                contract.unit_id,
                contract.evaluator_contract_digest,
                build_manifest.digest,
                grader_bundle_digest,
            ),
            encoding="utf-8",
        )
        try:
            _verify_base_image(podman, base_image, base_image_license_id)
        except (OSError, subprocess.SubprocessError):
            report = _image_failure(
                contract,
                build_manifest,
                "inconclusive",
                "runtime_unavailable",
                base_image=base_image,
                base_image_license_id=base_image_license_id,
            )
        except ValueError:
            report = _image_failure(
                contract,
                build_manifest,
                "failed",
                "base_image_unverified",
                base_image=base_image,
                base_image_license_id=base_image_license_id,
            )
        else:
            report = None
        if report is None:
            try:
                built = subprocess.run(
                    [
                        podman,
                        "build",
                        "--network=none",
                        "--pull=false",
                        "--file",
                        str(context / "Containerfile"),
                        "--tag",
                        image_name,
                        str(context),
                    ],
                    capture_output=True,
                    text=True,
                    timeout=300,
                    check=False,
                )
            except (OSError, subprocess.SubprocessError):
                report = _image_failure(
                    contract,
                    build_manifest,
                    "inconclusive",
                    "runtime_unavailable",
                    base_image=base_image,
                    base_image_license_id=base_image_license_id,
                )
            else:
                if built.returncode != 0:
                    report = _image_failure(
                        contract,
                        build_manifest,
                        "failed",
                        "image_build_failed",
                        base_image=base_image,
                        base_image_license_id=base_image_license_id,
                    )
                else:
                    report, binding = _inspect_and_smoke(
                        podman=podman,
                        image_name=image_name,
                        contract=contract,
                        index=index,
                        build_manifest=build_manifest,
                        bundle=bundle,
                        grader_bundle_digest=grader_bundle_digest,
                        base_image=base_image,
                        base_image_license_id=base_image_license_id,
                    )
        _remove_protected_context(context)
        if binding is not None:
            write_json_atomic(generation / "evaluator_binding.json", binding)
        write_json_atomic(generation / "evaluator_image_report.json", report)
        _publish_generation(generation, output_root / "evaluator-image")
        return report
    except BaseException:
        if generation is not None:
            shutil.rmtree(generation, ignore_errors=True)
        raise
    finally:
        try:
            os.lstat(context)
        except FileNotFoundError:
            pass
        else:
            _remove_protected_context(context)


def _protected_bundle(
    labels_path: Path,
    contract: PerturbHDTaskContract,
    index: PerturbHDCandidateIndex,
) -> dict[str, object]:
    try:
        import pandas as pd
    except ImportError as exc:
        raise RuntimeError("evaluator image construction requires pandas and pyarrow") from exc
    labels = pd.read_parquet(labels_path)
    if not {"pert", "pheno", "hit"}.issubset(labels.columns):
        raise ValueError("protected labels lack required columns")
    if not pd.api.types.is_bool_dtype(labels["hit"].dtype):
        raise ValueError("protected hits must use a boolean dtype")
    records: dict[tuple[str, str], bool] = {}
    for row in labels[["pert", "pheno", "hit"]].itertuples(index=False):
        key = (str(row.pert), str(row.pheno))
        if key in records:
            raise ValueError("protected labels contain duplicate rows")
        records[key] = bool(row.hit)
    ordered = []
    for row in index.rows:
        try:
            hit = records.pop((row.pert, row.pheno))
        except KeyError as exc:
            raise ValueError("protected labels do not cover the frozen index") from exc
        ordered.append({"pert": row.pert, "pheno": row.pheno, "hit": hit})
    if records:
        raise ValueError("protected labels contain rows outside the frozen index")
    return {
        "schema_version": 1,
        "unit_id": contract.unit_id,
        "budget": contract.budget_fraction,
        "fdr": contract.fdr_target,
        "rows": ordered,
    }


def _containerfile(
    base_image: str,
    unit_id: str,
    evaluator_contract_digest: str,
    build_manifest_digest: str,
    grader_bundle_digest: str,
) -> str:
    return (
        f"FROM {base_image}\n"
        "ENV PYTHONDONTWRITEBYTECODE=1\n"
        "ENV PYTHONPATH=/opt/perturb-hd\n"
        f'LABEL org.alphaapollo.perturbhd.unit-id="{unit_id}"\n'
        "LABEL org.alphaapollo.perturbhd.evaluator-contract-digest="
        f'"{evaluator_contract_digest}"\n'
        "LABEL org.alphaapollo.perturbhd.evaluator-build-manifest-digest="
        f'"{build_manifest_digest}"\n'
        "LABEL org.alphaapollo.perturbhd.grader-bundle-digest="
        f'"{grader_bundle_digest}"\n'
        "COPY alphaapollo /opt/perturb-hd/alphaapollo\n"
        "COPY evaluator-bundle.json /opt/perturb-hd/evaluator-bundle.json\n"
        "COPY --chmod=0500 evaluate /opt/perturb-hd/bin/evaluate\n"
        'ENTRYPOINT ["/opt/perturb-hd/bin/evaluate"]\n'
    )


def _inspect_and_smoke(
    *,
    podman: str,
    image_name: str,
    contract: PerturbHDTaskContract,
    index: PerturbHDCandidateIndex,
    build_manifest: PerturbHDEvaluatorBuildManifest,
    bundle: dict[str, object],
    grader_bundle_digest: str,
    base_image: str,
    base_image_license_id: str,
) -> tuple[PerturbHDEvaluatorImageReport, PerturbHDEvaluatorBinding | None]:
    try:
        inspected = subprocess.run(
            [podman, "image", "inspect", image_name],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return (
            _image_failure(
                contract,
                build_manifest,
                "inconclusive",
                "inspect_unavailable",
                base_image=base_image,
                base_image_license_id=base_image_license_id,
            ),
            None,
        )
    try:
        values = json.loads(inspected.stdout)
        value = values[0]
        digest = value["Digest"]
        labels = value["Config"]["Labels"]
    except (IndexError, KeyError, TypeError, json.JSONDecodeError):
        return (
            _image_failure(
                contract,
                build_manifest,
                "failed",
                "invalid_image_inspection",
                base_image=base_image,
                base_image_license_id=base_image_license_id,
            ),
            None,
        )
    expected_labels = {
        "org.alphaapollo.perturbhd.unit-id": contract.unit_id,
        "org.alphaapollo.perturbhd.evaluator-contract-digest": contract.evaluator_contract_digest,
        "org.alphaapollo.perturbhd.evaluator-build-manifest-digest": build_manifest.digest,
        "org.alphaapollo.perturbhd.grader-bundle-digest": grader_bundle_digest,
    }
    labels_verified = (
        inspected.returncode == 0
        and isinstance(labels, dict)
        and all(labels.get(key) == value for key, value in expected_labels.items())
        and _LABELS.issubset(labels)
    )
    if not isinstance(digest, str) or re.fullmatch(r"sha256:[0-9a-f]{64}", digest) is None:
        return (
            _image_failure(
                contract,
                build_manifest,
                "failed",
                "invalid_image_digest",
                base_image=base_image,
                base_image_license_id=base_image_license_id,
            ),
            None,
        )
    binding = PerturbHDEvaluatorBinding(
        evaluator_contract_digest=contract.evaluator_contract_digest,
        image_reference=f"{image_name}@{digest}",
    )
    smoke_passed = False
    if labels_verified:
        rows = tuple(RankingRow(row.pert, row.pheno, float(-row.position)) for row in index.rows)
        submission = RankingSubmission.validate(rows, (row.key for row in index.rows))
        try:
            expected = evaluate_request(
                bundle,
                {"schema_version": 1, "submissions": {"smoke": submission.to_wire()}},
            )
            actual = run_aggregate(
                PodmanEvaluationSandbox(binding.image_reference, executable=podman),
                {"smoke": submission},
            )
            if actual["smoke"].to_wire() != expected["aggregates"]["smoke"]:
                raise ValueError(
                    "protected evaluator smoke result differs from the canonical grader"
                )
            smoke_passed = True
        except Exception:
            smoke_passed = False
    if not labels_verified or not smoke_passed:
        reason = "image_labels_mismatch" if not labels_verified else "image_smoke_failed"
        return (
            PerturbHDEvaluatorImageReport(
                status="failed",
                unit_id=contract.unit_id,
                evaluator_binding_digest=binding.digest,
                expected_image_digest=digest,
                observed_image_digest=digest,
                evaluator_contract_digest=contract.evaluator_contract_digest,
                evaluator_build_manifest_digest=build_manifest.digest,
                grader_bundle_digest=grader_bundle_digest,
                base_image_reference=base_image,
                base_image_digest=base_image.rsplit("@", 1)[1],
                base_image_license_id=base_image_license_id,
                base_image_verified=True,
                labels_verified=labels_verified,
                smoke_test_passed=smoke_passed,
                reason_code=reason,
            ),
            None,
        )
    return (
        PerturbHDEvaluatorImageReport(
            status="passed",
            unit_id=contract.unit_id,
            evaluator_binding_digest=binding.digest,
            expected_image_digest=digest,
            observed_image_digest=digest,
            evaluator_contract_digest=contract.evaluator_contract_digest,
            evaluator_build_manifest_digest=build_manifest.digest,
            grader_bundle_digest=grader_bundle_digest,
            base_image_reference=base_image,
            base_image_digest=base_image.rsplit("@", 1)[1],
            base_image_license_id=base_image_license_id,
            base_image_verified=True,
            labels_verified=True,
            smoke_test_passed=True,
        ),
        binding,
    )


def _image_failure(
    contract: PerturbHDTaskContract,
    build_manifest: PerturbHDEvaluatorBuildManifest,
    status: str,
    reason_code: str,
    base_image: str,
    base_image_license_id: str,
    grader_bundle_digest: str | None = None,
) -> PerturbHDEvaluatorImageReport:
    return PerturbHDEvaluatorImageReport(
        status=status,
        unit_id=contract.unit_id,
        evaluator_contract_digest=contract.evaluator_contract_digest,
        evaluator_build_manifest_digest=build_manifest.digest,
        grader_bundle_digest=grader_bundle_digest or canonical_grader_bundle_digest(),
        base_image_reference=base_image,
        base_image_digest=base_image.rsplit("@", 1)[1],
        base_image_license_id=base_image_license_id,
        base_image_verified=False,
        labels_verified=False,
        smoke_test_passed=False,
        reason_code=reason_code,
    )


def _verify_base_image(podman: str, reference: str, expected_license: str) -> None:
    inspected = subprocess.run(
        [podman, "image", "inspect", reference],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    try:
        value = json.loads(inspected.stdout)[0]
        digest = value["Digest"]
        labels = value["Config"]["Labels"] or {}
    except (IndexError, KeyError, TypeError, json.JSONDecodeError) as exc:
        raise ValueError("base image inspection is invalid") from exc
    if inspected.returncode != 0 or digest != reference.rsplit("@", 1)[1]:
        raise ValueError("base image digest does not match its reference")
    if labels.get("org.opencontainers.image.licenses") != expected_license:
        raise ValueError("base image license label does not match its declaration")


def _stage_canonical_grader(context: Path) -> str:
    destination = context / "alphaapollo" / "common" / "grader" / "bio"
    destination.mkdir(parents=True)
    for package in (
        context / "alphaapollo",
        context / "alphaapollo" / "common",
        context / "alphaapollo" / "common" / "grader",
    ):
        (package / "__init__.py").write_text("", encoding="utf-8")
    for module in (models, metrics, image_entrypoint):
        source = Path(module.__file__).resolve()
        shutil.copyfile(source, destination / source.name)
    (destination / "__init__.py").write_text("", encoding="utf-8")
    return canonical_grader_bundle_digest()


def canonical_grader_bundle_digest() -> str:
    digest = hashlib.sha256()
    for module in (models, metrics, image_entrypoint):
        source = Path(module.__file__).resolve()
        digest.update(source.name.encode())
        digest.update(b"\0")
        digest.update(source.read_bytes())
    return f"sha256:{digest.hexdigest()}"


def canonical_metrics_digest() -> str:
    digest = hashlib.sha256()
    for module in (models, metrics):
        source = Path(module.__file__).resolve()
        digest.update(source.name.encode())
        digest.update(b"\0")
        digest.update(source.read_bytes())
    return f"sha256:{digest.hexdigest()}"


def _publish_generation(staging: Path, destination: Path) -> None:
    try:
        metadata = os.lstat(destination)
    except FileNotFoundError:
        pass
    else:
        if stat.S_ISLNK(metadata.st_mode) or not stat.S_ISDIR(metadata.st_mode):
            raise ValueError("evaluator-image destination must be a real directory")
    commit_directory(staging, destination, replace=True)


def _remove_protected_context(context: Path) -> None:
    shutil.rmtree(context)
    try:
        os.lstat(context)
    except FileNotFoundError:
        return
    raise RuntimeError("protected evaluator image context could not be removed")


__all__ = [
    "build_evaluator_image",
    "canonical_grader_bundle_digest",
    "canonical_metrics_digest",
]
