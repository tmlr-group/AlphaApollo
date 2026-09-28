"""Stable CLI and exports for the VCC 2025 frozen-STATE experiment."""

from examples.bio._vcc2025.acquisition import acquire_vcc_assets as acquire_vcc_assets
from examples.bio._vcc2025.acquisition import acquire_vcc_assets_https as acquire_vcc_assets_https
from examples.bio._vcc2025.cli import main as main
from examples.bio._vcc2025.preflight import CELL_EVAL_COMMIT as CELL_EVAL_COMMIT
from examples.bio._vcc2025.preflight import (
    CELL_EVAL_SOURCE_ARCHIVE_BYTES as CELL_EVAL_SOURCE_ARCHIVE_BYTES,
)
from examples.bio._vcc2025.preflight import (
    CELL_EVAL_SOURCE_ARCHIVE_NAME as CELL_EVAL_SOURCE_ARCHIVE_NAME,
)
from examples.bio._vcc2025.preflight import (
    CELL_EVAL_SOURCE_ARCHIVE_SHA256 as CELL_EVAL_SOURCE_ARCHIVE_SHA256,
)
from examples.bio._vcc2025.preflight import (
    CELL_EVAL_SOURCE_ARCHIVE_URL as CELL_EVAL_SOURCE_ARCHIVE_URL,
)
from examples.bio._vcc2025.preflight import CELL_EVAL_VERSION as CELL_EVAL_VERSION
from examples.bio._vcc2025.preflight import DEFAULT_RUN_DIR as DEFAULT_RUN_DIR
from examples.bio._vcc2025.preflight import EXPERIMENT_ID as EXPERIMENT_ID
from examples.bio._vcc2025.preflight import GCLOUD_ARCHIVE_BYTES as GCLOUD_ARCHIVE_BYTES
from examples.bio._vcc2025.preflight import GCLOUD_ARCHIVE_NAME as GCLOUD_ARCHIVE_NAME
from examples.bio._vcc2025.preflight import GCLOUD_ARCHIVE_SHA256 as GCLOUD_ARCHIVE_SHA256
from examples.bio._vcc2025.preflight import GCLOUD_ARCHIVE_URL as GCLOUD_ARCHIVE_URL
from examples.bio._vcc2025.preflight import GCLOUD_VERSION as GCLOUD_VERSION
from examples.bio._vcc2025.preflight import OFFICIAL_OBJECTS as OFFICIAL_OBJECTS
from examples.bio._vcc2025.preflight import STATE_CHECKPOINT_SHA256 as STATE_CHECKPOINT_SHA256
from examples.bio._vcc2025.preflight import STATE_REQUIRED_FILES as STATE_REQUIRED_FILES
from examples.bio._vcc2025.preflight import AcquisitionConfig as AcquisitionConfig
from examples.bio._vcc2025.preflight import AnonymousAcquisitionConfig as AnonymousAcquisitionConfig
from examples.bio._vcc2025.preflight import CommandResult as CommandResult
from examples.bio._vcc2025.preflight import CommandRunner as CommandRunner
from examples.bio._vcc2025.preflight import OfficialObject as OfficialObject
from examples.bio._vcc2025.preflight import PreflightConfig as PreflightConfig
from examples.bio._vcc2025.preflight import run_preflight as run_preflight

if __name__ == "__main__":
    main()
