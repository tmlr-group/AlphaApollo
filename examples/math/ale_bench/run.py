"""Launch a bounded ALE integration check with Apollo or prepare Diana's subset run."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import replace
from pathlib import Path, PurePosixPath

import yaml

from alphaapollo.workflows.config import compose_config_mapping, parse_run_config
from alphaapollo.workflows.prepare_math import prepare
from alphaapollo.workflows.run import load_prepared_inputs, run_workflow
from alphaapollo.workflows.workspace_binding import WorkflowWorkspaceBinding


def bind_images(config, inputs):
    """Project prepared public image paths into each task's tool workspace."""
    sources = {item.input_id: item for item in inputs}
    identity = {"kind": "apollo.ale-public-images.v1"}
    runtime = config.runtimes["solver"]
    config = replace(
        config,
        runtimes={
            **config.runtimes,
            "solver": replace(
                runtime,
                options={**runtime.options, "workspace_binding_identity": identity},
            ),
        },
    )

    def stage(task, workspace):
        item = sources[task.metadata["workflow_input_id"]]
        images = item.metadata.get("public_assets", {}).get("statement_images", ())
        for image in images:
            for frame in image["frames"]:
                relative = PurePosixPath(frame["path"])
                if relative.is_absolute() or ".." in relative.parts or not relative.parts:
                    raise ValueError("Invalid public image path")
                root = Path(item.metadata["public_asset_directory"]).resolve(strict=True)
                source = (root / relative).resolve(strict=True)
                if not source.is_relative_to(root):
                    raise ValueError("Public image escapes its prepared directory")
                payload = source.read_bytes()
                if (
                    len(payload) != frame["size_bytes"]
                    or hashlib.sha256(payload).hexdigest() != frame["sha256"]
                ):
                    raise ValueError("Prepared public image changed")
                destination = workspace / "public-assets" / relative
                if destination.is_symlink() or not destination.resolve().is_relative_to(workspace):
                    raise ValueError("Public image destination escapes the workspace")
                destination.parent.mkdir(parents=True, exist_ok=True)
                if destination.exists():
                    if destination.read_bytes() != payload:
                        raise ValueError("Public image changed between solver calls")
                else:
                    with destination.open("xb") as stream:
                        stream.write(payload)
                    destination.chmod(0o400)

    projected = tuple(
        replace(item, metadata={**item.metadata, "public_asset_directory": "public-assets"})
        for item in inputs
    )
    return config, projected, WorkflowWorkspaceBinding("solver", identity, stage)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deployment", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--task", action="append", required=True, help="official ID; repeat for subset"
    )
    parser.add_argument("--route", choices=("apollo", "diana"), default="apollo")
    parser.add_argument("--rounds", type=int, default=1, help="Apollo public-feedback rounds")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args(argv)
    if args.route == "diana" and args.rounds != 1:
        parser.error("Diana's execution-api smoke uses one proposal; --rounds must be 1")
    settings = json.loads(args.deployment.read_text())
    output = args.output.resolve()
    raw = compose_config_mapping(Path(__file__).with_name("config_apollo_pi.yaml"))
    options = raw["runtimes"]["solver"]["options"]
    options.update(
        model=settings["model"],
        workspace_tool_image=settings["workspace_tool_image"],
        reuse_session=False,
    )
    options["session"].update(settings["session"])
    verifier = raw["verifiers"]["benchmark"]["options"]["config"]
    verifier.update(
        data_dir=str(Path(settings["data_dir"]).resolve()),
        upstream_root=str(Path(settings["upstream_root"]).resolve()),
        private_final=False,
        n_public_cases=1,
        num_workers=1,
    )
    parse_run_config(raw, base_dir=output)
    output.mkdir(parents=True, exist_ok=False)
    source = output / "source.yaml"
    source.write_text(yaml.safe_dump(raw, sort_keys=False))
    prepare(source, output / "prepared", official_ids=args.task, rounds=args.rounds)
    run_path = output / "prepared/run.yaml"
    prepared = yaml.safe_load(run_path.read_text())
    if args.route == "diana":
        # Diana supplies the public problem and owns formal scoring. Its Apollo
        # subject is solver-only, not the prepared Apollo feedback workflow.
        prepared["verifiers"] = {}
        prepared["execution"].pop("limit", None)
        workflow = prepared["workflow"]
        prepared["workflow"] = {
            "version": 1,
            "name": "ale_apollo_single_proposal",
            "roles": [workflow["roles"][0]],
            "steps": [{**workflow["steps"][0], "output": True}],
            "entry_step": "propose",
            "transitions": [],
        }
        solver = output / "solver.yaml"
        parse_run_config(prepared, base_dir=output)
        solver.write_text(yaml.safe_dump(prepared, sort_keys=False))
        diana = {
            "run_id": output.name,
            "output_dir": str(output / "diana"),
            "max_concurrent": 1,
            "num_samples": 1,
            "task_retries": 0,
            "strict_isolation": False,
            "agent": {
                "name": "apollo",
                "version": "execution-api.v1",
                "config": {"config_path": str(solver), "output_root": str(output / "apollo")},
            },
            "benchmark": {
                "name": "ale_bench",
                "config": {
                    "problem_ids": args.task,
                    "lite_version": False,
                    "code_language": "cpp20",
                    "judge_version": "202301",
                },
            },
            "scorer": {
                "name": "ale_bench",
                "config": {
                    "evaluation_mode": "public",
                    "submission_source": "response",
                    "record_case_results": True,
                    "num_workers": 1,
                    "reuse_containers": True,
                    "session_duration_seconds": 600,
                },
            },
        }
        path = output / "diana.yaml"
        path.write_text(yaml.safe_dump(diana, sort_keys=False))
        print(f"Prepared Diana subset. Run: alphadiana run {path}")
        return 0
    if args.prepare_only:
        print(f"Prepared Apollo run in {output}; rerun with a new --output to execute.")
        return 0
    config = parse_run_config(prepared, base_dir=run_path.parent)
    config, inputs, binding = bind_images(config, load_prepared_inputs(config))
    results = run_workflow(config, inputs=inputs, workspace_binding=binding)
    return 0 if results and all(result.status == "completed" for result in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
