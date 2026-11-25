"""Build outcome-free split manifests from the public PerturbHD archive."""

import argparse
from pathlib import Path

from alphadiana.data_preprocess.bio.perturbhd import acquire_source, build_artifact_split_manifests


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()

    archive = acquire_source("analysis-data", args.cache_root)
    report = build_artifact_split_manifests(archive, args.output_root)
    split_build = args.output_root.expanduser().resolve() / "split-build"
    if report.status == "failed":
        report_path = split_build / "reports/split-build.json"
        parser.exit(1, f"Split preparation failed. See {report_path}\n")
    # The archive supplies membership evidence. GEARS reconstruction has its own readiness check.
    print(split_build / "splits")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
