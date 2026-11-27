"""Prepare and verify the reviewed identity files for one STATE image build."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

from alphacore.environments.bio.state_model import load_state_model_binding
from alphadiana.data_preprocess.bio.state_mapping import load_state_public_mapping

from alphaapollo.domains.bio.tools.state_image_identity import (
    verify_state_image_identity,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binding", type=Path, required=True)
    parser.add_argument("--mapping-root", type=Path)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--model-python", type=Path, help="Python from the pinned STATE environment"
    )
    args = parser.parse_args()

    binding = load_state_model_binding(args.binding)
    mapping_options = {} if args.mapping_root is None else {"mapping_root": args.mapping_root}
    mapping = load_state_public_mapping(binding.model_spec, **mapping_options)
    release_mode = "fewshot" if binding.model_spec.mode == "fewshot" else "zeroshot"
    identity = {
        "schema_version": 1,
        "model_spec": binding.model_spec.model_dump(mode="json"),
        "model_spec_digest": binding.model_spec.digest,
        "tool_contract_version": binding.runtime_binding.tool_contract_version,
        "release": f"{release_mode}/{binding.model_spec.cell_context}",
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    identity_path = args.output_dir / "state-model-identity.json"
    mapping_path = args.output_dir / "state-public-mapping.json"
    identity_path.write_text(
        json.dumps(identity, sort_keys=True, separators=(",", ":")),
        encoding="utf-8",
    )
    mapping_path.write_text(
        json.dumps(
            mapping.model_dump(mode="json"),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    if args.model_python is None:
        verify_state_image_identity(
            identity_path=identity_path,
            mapping_path=mapping_path,
            model_dir=args.model_dir,
            verify_runtime_version=False,
        )
    else:
        # The Bio host environment resolves bindings and mappings. STATE's own
        # Python loads the released Torch and pickle metadata used to verify axes.
        verifier = Path(__file__).resolve().parents[1] / (
            "alphaapollo/domains/bio/tools/state_image_identity.py"
        )
        subprocess.run(
            [
                str(args.model_python),
                "-I",
                "-c",
                "import runpy, sys; "
                "runpy.run_path(sys.argv[1])['verify_state_image_identity']("
                "identity_path=sys.argv[2], mapping_path=sys.argv[3], model_dir=sys.argv[4])",
                str(verifier),
                str(identity_path),
                str(mapping_path),
                str(args.model_dir),
            ],
            check=True,
        )
    print(json.dumps(identity, sort_keys=True))


if __name__ == "__main__":
    main()
