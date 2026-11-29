from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path

from examples.bio import vcc2025_frozen_vc_analog as vcc
from examples.bio.vcc2025_frozen_vc_analog import (
    AcquisitionConfig,
    AnonymousAcquisitionConfig,
    CommandResult,
    OfficialObject,
    PreflightConfig,
    _crc32c_base64,
    _inspect_image,
    acquire_vcc_assets,
    acquire_vcc_assets_https,
    run_preflight,
)


def test_existing_asset_and_archive_timestamps_are_utc(tmp_path: Path) -> None:
    asset = vcc._asset_path(tmp_path, vcc.OFFICIAL_OBJECTS[0])
    asset.parent.mkdir(parents=True, exist_ok=True)
    asset.write_bytes(b"fixture")
    tools = tmp_path / "tools"
    tools.mkdir()
    for name in (vcc.GCLOUD_ARCHIVE_NAME, vcc.CELL_EVAL_SOURCE_ARCHIVE_NAME):
        (tools / name).write_bytes(b"fixture")
    records, _ = vcc._inspect_assets(tmp_path)
    gcloud, _ = vcc._inspect_gcloud_archive(tmp_path)
    cell_eval = vcc._inspect_cell_eval_archive(tmp_path)
    assert all(row["acquired_at"].endswith("+00:00") for row in (records[0], gcloud, cell_eval))


def test_crc32c_matches_gcs_encoding(tmp_path: Path) -> None:
    sample = tmp_path / "sample.bin"
    sample.write_bytes(b"abc")
    assert _crc32c_base64(sample) == "Nks/tw=="


def _missing_command(argv: tuple[str, ...]) -> CommandResult:
    return CommandResult(argv, False, None, "", f"{argv[0]} not found")


def test_preflight_fails_closed_and_writes_audit(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    asset_dir = tmp_path / "assets"
    asset_dir.mkdir()
    run_dir.mkdir()
    (run_dir / "experiment.yaml").write_text(
        json.dumps({"protocol_amendments": [{"id": "transport", "scope": "asset_only"}]}),
        encoding="utf-8",
    )

    exit_code = run_preflight(
        PreflightConfig(
            run_dir=run_dir,
            asset_dir=asset_dir,
            state_image=None,
            checkpoint_dir=None,
            requester_pays_project=None,
        ),
        run_command=_missing_command,
    )

    audit = json.loads((run_dir / "audit.json").read_text(encoding="utf-8"))
    assert exit_code == 2
    assert audit["status"] == "engineering_blocked"
    assert "requester_pays_project_not_configured" in audit["blockers"]
    assert "state_image_not_configured" in audit["blockers"]
    assert all(asset["sha256"] is None for asset in audit["official_assets"])
    assert all(asset["version_or_generation"] for asset in audit["official_assets"])
    assert audit["download_policy"]["recursive_download_forbidden"] is True
    assert audit["download_policy"]["fastq_excluded"] is True
    assert (run_dir / "environment.lock").is_file()
    experiment = json.loads((run_dir / "experiment.yaml").read_text(encoding="utf-8"))
    assert experiment["protocol_amendments"] == [{"id": "transport", "scope": "asset_only"}]
    metric_mapping = json.loads(
        (run_dir / "protocol/official_metric_mapping.json").read_text(encoding="utf-8")
    )
    assert {
        metric["display_name"]: metric["cell_eval_field"] for metric in metric_mapping["metrics"]
    } == {"PDS": "discrimination_score_l1", "DES": "overlap_at_N", "MAE": "mae"}
    assert metric_mapping["synthetic_conformance"]["status"] == "not_run"
    report = (run_dir / "report.md").read_text(encoding="utf-8")
    assert "No biological" in report
    assert "PDS, DES, MAE" in report


def test_image_must_use_an_immutable_digest() -> None:
    evidence, blockers = _inspect_image("localhost/state:latest", _missing_command)

    assert evidence["reference"] == "localhost/state:latest"
    assert blockers == ["state_image_not_immutable"]


def test_image_checkpoint_is_verified_from_digest_and_bytes() -> None:
    reference = "localhost/state@sha256:" + "a" * 64

    def run(argv: tuple[str, ...]) -> CommandResult:
        if argv[1:3] == ("image", "inspect"):
            output = json.dumps(
                [
                    {
                        "RepoDigests": [reference],
                        "Config": {
                            "Labels": {
                                "org.opencontainers.image.state.checkpoint.sha256": (
                                    "c2958735362cbef308ba1de407ba02c1e771c729a96e106cbde75ed3ddde4f41"
                                )
                            }
                        },
                    }
                ]
            )
        else:
            output = (
                "c2958735362cbef308ba1de407ba02c1e771c729a96e106cbde75ed3ddde4f41  "
                "/models/fewshot/k562/checkpoints/best.ckpt"
            )
        return CommandResult(argv, True, 0, output, "")

    evidence, blockers = _inspect_image(reference, run)

    assert blockers == []
    assert evidence["baked_checkpoint_verified"] is True


def test_acquisition_validates_metadata_before_atomic_publish(tmp_path: Path) -> None:
    official = OfficialObject(
        "tiny",
        "virtual-cell-challenge/2025/train/tiny.bin",
        "123",
        3,
    )
    run_dir = tmp_path / "run"
    asset_dir = tmp_path / "source-assets"

    def metadata(argv: tuple[str, ...]) -> CommandResult:
        if argv[1] == "version":
            output = json.dumps({"Google Cloud SDK": "582.0.0"})
        else:
            output = json.dumps(
                {
                    "name": official.object_name,
                    "generation": official.generation,
                    "size": str(official.bytes),
                }
            )
        return CommandResult(argv, True, 0, output, "")

    def transfer(argv: tuple[str, ...]) -> CommandResult:
        assert "--no-clobber" not in argv
        assert "--if-generation-match=123" in argv
        Path(argv[4]).write_bytes(b"abc")
        return CommandResult(argv, True, 0, "copied", "")

    exit_code = acquire_vcc_assets(
        AcquisitionConfig(run_dir, asset_dir, "billing-project", "gcloud"),
        objects=(official,),
        metadata_command=metadata,
        transfer_command=transfer,
    )

    published = asset_dir / "train/tiny.bin"
    audit = json.loads((run_dir / "acquisition_audit.json").read_text(encoding="utf-8"))
    assert exit_code == 0
    assert published.read_bytes() == b"abc"
    assert not tuple(published.parent.glob("*.partial"))
    assert audit["status"] == "acquired"
    assert audit["acquired_assets"][0]["sha256"] == (
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    )


def test_acquisition_stops_before_transfer_on_generation_mismatch(tmp_path: Path) -> None:
    official = OfficialObject(
        "tiny",
        "virtual-cell-challenge/2025/train/tiny.bin",
        "123",
        3,
    )
    transferred = False

    def metadata(argv: tuple[str, ...]) -> CommandResult:
        if argv[1] == "version":
            output = json.dumps({"Google Cloud SDK": "582.0.0"})
        else:
            output = json.dumps(
                {"name": official.object_name, "generation": "changed", "size": "3"}
            )
        return CommandResult(argv, True, 0, output, "")

    def transfer(argv: tuple[str, ...]) -> CommandResult:
        nonlocal transferred
        transferred = True
        return CommandResult(argv, True, 0, "", "")

    exit_code = acquire_vcc_assets(
        AcquisitionConfig(tmp_path / "run", tmp_path / "assets", "project", "gcloud"),
        objects=(official,),
        metadata_command=metadata,
        transfer_command=transfer,
    )

    assert exit_code == 2
    assert transferred is False


def test_https_acquisition_records_amendment_and_publishes_atomically(
    tmp_path: Path,
) -> None:
    official = OfficialObject(
        "tiny",
        "virtual-cell-challenge/2025/train/tiny.bin",
        "123",
        3,
    )
    run_dir = tmp_path / "run"
    asset_dir = tmp_path / "assets"

    def metadata(_official: OfficialObject) -> dict[str, object]:
        return {
            "name": official.object_name,
            "generation": official.generation,
            "size": str(official.bytes),
        }

    def download(_official: OfficialObject, partial: Path) -> dict[str, object]:
        partial.write_bytes(b"abc")
        return {"status": 200, "generation": official.generation}

    exit_code = acquire_vcc_assets_https(
        AnonymousAcquisitionConfig(run_dir, asset_dir),
        objects=(official,),
        metadata_reader=metadata,
        downloader=download,
    )

    experiment = json.loads((run_dir / "experiment.yaml").read_text(encoding="utf-8"))
    audit = json.loads((run_dir / "acquisition_audit.json").read_text(encoding="utf-8"))
    assert exit_code == 0
    assert (asset_dir / "train/tiny.bin").read_bytes() == b"abc"
    assert audit["access_mode"] == "anonymous_generation_pinned_gcs_https"
    assert audit["status"] == "acquired"
    assert experiment["protocol_amendments"][0]["scope"] == "asset_transport_only"


def test_https_acquisition_reuses_existing_asset_only_after_remote_digest_check(
    tmp_path: Path,
) -> None:
    official = OfficialObject(
        "tiny",
        "virtual-cell-challenge/2025/train/tiny.bin",
        "123",
        3,
    )
    run_dir = tmp_path / "run"
    asset_dir = tmp_path / "assets"
    published = asset_dir / "train/tiny.bin"
    published.parent.mkdir(parents=True)
    published.write_bytes(b"abc")
    remote_md5 = base64.b64encode(hashlib.md5(b"abc").digest()).decode("ascii")

    def metadata(_official: OfficialObject) -> dict[str, object]:
        return {
            "name": official.object_name,
            "generation": official.generation,
            "size": str(official.bytes),
            "md5Hash": remote_md5,
        }

    def unexpected_download(_official: OfficialObject, _partial: Path) -> dict[str, object]:
        raise AssertionError("verified existing assets must not be downloaded again")

    exit_code = acquire_vcc_assets_https(
        AnonymousAcquisitionConfig(run_dir, asset_dir),
        objects=(official,),
        metadata_reader=metadata,
        downloader=unexpected_download,
    )

    audit = json.loads((run_dir / "acquisition_audit.json").read_text(encoding="utf-8"))
    assert exit_code == 0
    assert audit["transfers"][0]["status"] == "reused_verified_existing"
    assert audit["acquired_assets"][0]["sha256"] == hashlib.sha256(b"abc").hexdigest()
