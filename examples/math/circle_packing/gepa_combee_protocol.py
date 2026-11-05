"""Generate and run the matched GEPA versus GEPA+ComBEE protocol."""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from types import MappingProxyType
from typing import Any

EXPERIMENTS = ("equal-resource", "equal-opportunity")
CHECKPOINTS = ("selected_final_incumbent", "last_completed_proposal", "best_in_search")
PAIR_ORDERS = (
    ("gepa", "combee"),
    ("combee", "gepa"),
    ("gepa", "combee"),
    ("combee", "gepa"),
)


@dataclass(frozen=True, slots=True)
class Arm:
    sequence_index: int
    experiment: str
    pair: int
    method: str
    seed: int
    config: Path
    arm_root: Path


@dataclass(frozen=True, slots=True)
class Reevaluation:
    sequence_index: int
    experiment: str
    pair: int
    repeat: int
    checkpoint: str
    method: str
    seed: int
    arm_root: Path


def _repository_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _fresh_directory(path: Path, *, name: str) -> Path:
    resolved = path.expanduser().resolve()
    if resolved.exists() and any(resolved.iterdir()):
        raise ValueError(f"{name} must be absent or empty: {resolved}")
    resolved.mkdir(parents=True, exist_ok=True)
    return resolved


def _base_recipe() -> dict[str, Any]:
    import yaml

    source = _repository_root() / "examples/math/circle_packing/configs/optimization_gepa.yaml"
    value = yaml.safe_load(source.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"AlphaHebe recipe is not a mapping: {source}")
    return value


def _write_yaml(path: Path, payload: Mapping[str, Any]) -> None:
    import yaml

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(dict(payload), sort_keys=False), encoding="utf-8")


def _arm_recipe(
    base: Mapping[str, Any],
    *,
    arm: Arm,
    base_url: str,
    sandbox_image: str,
) -> dict[str, Any]:
    recipe = deepcopy(dict(base))
    recipe["output_directory"] = str(arm.arm_root / "alphahebe")

    run = recipe["run"]
    solver = run["runtimes"]["solver"]["options"]
    solver["backend"]["options"].update(base_url=base_url, max_retries=0, timeout=5000)
    solver["model"] = "gpt-5.6-luna"
    solver["sampling"].update(
        temperature=0.2,
        max_tokens=32768,
        top_p=0.95,
        seed=arm.seed,
    )
    run["environment"]["options"].update(sandbox_image=sandbox_image, timeout_s=600)
    run["execution"].update(
        samples=1,
        seed=arm.seed,
        limit=1,
        concurrency=1,
        resume=False,
    )

    prompt_search = recipe["alphahebe"]["prompt_search"]
    prompt_search.update(steps=20, batch_size=4)
    prompt_search["endpoint"].update(
        base_url=base_url,
        model="gpt-5.6-luna",
        temperature=0.2,
        request_timeout_s=5000,
    )
    prompt_search["reflection_endpoint"].update(
        base_url=base_url,
        model="gpt-5.6-terra",
        temperature=0.7,
        request_timeout_s=5000,
        max_retries=0,
        max_concurrency=1,
    )
    reflection_calls = (
        60 if arm.experiment == "equal-opportunity" and arm.method == "combee" else 20
    )
    prompt_search["budget"].update(
        task_calls=181,
        reflection_calls=reflection_calls,
        verify_calls=181,
        max_tokens=32768,
        wall_time_s=57600,
        seed=arm.seed,
    )
    training_row = deepcopy(prompt_search["data"]["train"][0])
    prompt_search["data"]["train"] = [deepcopy(training_row) for _ in range(4)]

    optimizer = prompt_search["optimizer_config"]
    optimizer.update(
        reflection_minibatch_size=4,
        candidate_selection_strategy="pareto",
        cache_evaluation=False,
        evaluation={"parallel": False, "max_workers": 1},
        run_dir=str(arm.arm_root / "gepa"),
        resume=False,
    )
    if arm.method == "gepa":
        optimizer["reflection_strategy"] = "standard"
        optimizer.pop("combee", None)
    else:
        optimizer["reflection_strategy"] = "combee"
        optimizer["combee"] = {
            "duplication_factor": 2,
            "batch_reflection": True,
            "require_concurrent_transport": False,
            "retry": {
                "cache_completed_calls": True,
                "restore_rng_on_failure": True,
            },
            "batch_controller": {"mode": "fixed", "fixed_size": 4},
        }
    return recipe


def _planned_arms(root: Path) -> list[Arm]:
    arms: list[Arm] = []
    sequence_index = 0
    for experiment in EXPERIMENTS:
        for pair, order in enumerate(PAIR_ORDERS, start=1):
            for method in order:
                sequence_index += 1
                relative = Path(experiment) / f"pair-{pair}" / method
                arms.append(
                    Arm(
                        sequence_index=sequence_index,
                        experiment=experiment,
                        pair=pair,
                        method=method,
                        seed=pair - 1,
                        config=root / "configs" / relative.with_suffix(".yaml"),
                        arm_root=root / "runs" / relative,
                    )
                )
    return arms


def generate(root: Path, *, base_url: str, sandbox_image: str) -> Path:
    """Write the frozen 16-arm search design and serial run manifest."""

    if not base_url.strip() or not sandbox_image.strip():
        raise ValueError("base_url and sandbox_image must be non-empty")
    output = _fresh_directory(root, name="protocol root")
    arms = _planned_arms(output)
    base = _base_recipe()
    for arm in arms:
        _write_yaml(
            arm.config,
            _arm_recipe(base, arm=arm, base_url=base_url, sandbox_image=sandbox_image),
        )

    manifest = output / "run-sequence.tsv"
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(Arm.__dataclass_fields__)
        for arm in arms:
            writer.writerow(asdict(arm).values())
    metadata = {
        "schema_version": 1,
        "models": {"task": "gpt-5.6-luna", "reflection": "gpt-5.6-terra"},
        "task": "circle-packing-26",
        "search_arms": 16,
        "matched_pairs_per_experiment": 4,
        "seeds": [0, 1, 2, 3],
        "feedback_records_per_reflection": 4,
        "reevaluations": 240,
        "base_url": base_url,
        "sandbox_image": sandbox_image,
    }
    (output / "protocol.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return manifest


def _read_arms(manifest: Path) -> list[Arm]:
    with manifest.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    arms = [
        Arm(
            sequence_index=int(row["sequence_index"]),
            experiment=row["experiment"],
            pair=int(row["pair"]),
            method=row["method"],
            seed=int(row["seed"]),
            config=Path(row["config"]),
            arm_root=Path(row["arm_root"]),
        )
        for row in rows
    ]
    if len(arms) != 16 or [arm.sequence_index for arm in arms] != list(range(1, 17)):
        raise ValueError("run manifest must contain exactly the ordered 16-arm design")
    return arms


def run_search(manifest: Path, *, dry_run: bool = False) -> None:
    """Run every search arm serially and stop at the first failed arm."""

    if not os.environ.get("ALPHAAPOLLO_API_KEY", "").strip() and not dry_run:
        raise ValueError("ALPHAAPOLLO_API_KEY must be set")
    for arm in _read_arms(manifest.resolve()):
        command = [
            sys.executable,
            "-m",
            "alphaapollo.applications.optimization.main",
            str(arm.config),
        ]
        if dry_run:
            print(" ".join(command))
            continue
        if arm.arm_root.exists():
            raise ValueError(
                f"arm output already exists; refusing a selective rerun: {arm.arm_root}"
            )
        arm.arm_root.mkdir(parents=True)
        (arm.arm_root / "started.marker").touch()
        import yaml

        recipe = yaml.safe_load(arm.config.read_text(encoding="utf-8"))
        base_url = recipe["alphahebe"]["prompt_search"]["reflection_endpoint"]["base_url"]
        environment = os.environ.copy()
        environment["ALPHAAPOLLO_BASE_URL"] = base_url
        with (arm.arm_root / "driver.stdout.log").open("w", encoding="utf-8") as stdout:
            with (arm.arm_root / "driver.stderr.log").open("w", encoding="utf-8") as stderr:
                completed = subprocess.run(
                    command,
                    stdout=stdout,
                    stderr=stderr,
                    check=False,
                    env=environment,
                )
        (arm.arm_root / "exit-code.txt").write_text(f"{completed.returncode}\n", encoding="utf-8")
        if completed.returncode != 0:
            (arm.arm_root / "failed.marker").touch()
            raise RuntimeError(f"arm {arm.sequence_index} failed: {arm.arm_root}")
        (arm.arm_root / "completed.marker").touch()


def reevaluation_schedule(arms: Sequence[Arm]) -> list[Reevaluation]:
    """Return the frozen 240-row paired reevaluation schedule."""

    indexed = {(arm.experiment, arm.pair, arm.method): arm for arm in arms}
    rows: list[Reevaluation] = []
    sequence_index = 0
    for experiment_index, experiment in enumerate(EXPERIMENTS):
        for pair, search_order in enumerate(PAIR_ORDERS, start=1):
            for repeat in range(1, 6):
                offset = (pair + repeat - 2) % len(CHECKPOINTS)
                checkpoint_order = CHECKPOINTS[offset:] + CHECKPOINTS[:offset]
                method_order = search_order if repeat % 2 else tuple(reversed(search_order))
                for checkpoint in checkpoint_order:
                    checkpoint_index = CHECKPOINTS.index(checkpoint)
                    seed = (
                        100000
                        + experiment_index * 10000
                        + pair * 1000
                        + repeat * 10
                        + checkpoint_index
                    )
                    for method in method_order:
                        sequence_index += 1
                        arm = indexed[(experiment, pair, method)]
                        rows.append(
                            Reevaluation(
                                sequence_index=sequence_index,
                                experiment=experiment,
                                pair=pair,
                                repeat=repeat,
                                checkpoint=checkpoint,
                                method=method,
                                seed=seed,
                                arm_root=arm.arm_root,
                            )
                        )
    if len(rows) != 240:
        raise AssertionError(f"expected 240 reevaluations, got {len(rows)}")
    return rows


def _plain(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_plain(item) for item in value]
    return value


def _with_runtime_seed(config: Any, seed: int) -> Any:
    from alphaapollo.workflows.config import ExecutionConfig, ResourceConfig

    runtimes = {}
    for name, resource in config.runtimes.items():
        options = _plain(resource.options)
        sampling = dict(options.get("sampling", {}))
        sampling["seed"] = seed
        options["sampling"] = sampling
        runtimes[name] = ResourceConfig(type=resource.type, options=options)
    return replace(
        config,
        runtimes=MappingProxyType(runtimes),
        execution=ExecutionConfig(samples=1, seed=seed, limit=1, concurrency=1, resume=False),
    )


def _candidate_text(candidate: Mapping[str, str]) -> str:
    value = candidate.get("current_candidate")
    if not isinstance(value, str) or not value.strip():
        raise ValueError("GEPA candidate is missing current_candidate text")
    return value


def _checkpoint_prompts(arm: Arm) -> dict[str, str]:
    import yaml
    from gepa.core.result import GEPAResult
    from gepa.core.state import GEPAState

    result_path = arm.arm_root / "alphahebe/optimization-result.json"
    result = json.loads(result_path.read_text(encoding="utf-8"))
    config = yaml.safe_load(arm.config.read_text(encoding="utf-8"))
    optimizer = config["alphahebe"]["prompt_search"]["optimizer_config"]
    state = GEPAState.load(str(Path(optimizer["run_dir"])))
    snapshot = GEPAResult.from_state(state, str_candidate_key="current_candidate")

    if result["selected"] == "candidate":
        selected_text = result["proposal"]["patch"]["after_text"]
    elif result["selected"] == "incumbent":
        selected_text = config["run"]["workflow"]["roles"][0]["system_prompt"]
    else:
        raise ValueError(f"unknown AlphaHebe selection in {result_path}")
    best = snapshot.best_candidate
    if not isinstance(best, str):
        raise TypeError("GEPA best candidate did not unwrap to text")
    return {
        "selected_final_incumbent": selected_text,
        "last_completed_proposal": _candidate_text(state.program_candidates[-1]),
        "best_in_search": best,
    }


def _load_arm_config(arm: Arm) -> Any:
    from alphaapollo.applications.optimization.config import load_config

    config = load_config(arm.config)
    if not config.search.run_config.dataset.path.is_file():
        raise ValueError(f"search dataset is missing; run the arm first: {arm.arm_root}")
    return config


def run_reevaluation(manifest: Path, *, dry_run: bool = False) -> Path:
    """Independently reevaluate three checkpoints five times per matched arm."""

    arms = _read_arms(manifest.resolve())
    schedule = reevaluation_schedule(arms)
    root = manifest.resolve().parent
    output = root / "reevaluation/records.jsonl"
    if dry_run:
        print(json.dumps({"reevaluations": len(schedule), "output": str(output)}))
        return output
    if not os.environ.get("ALPHAAPOLLO_API_KEY", "").strip():
        raise ValueError("ALPHAAPOLLO_API_KEY must be set")
    if output.exists() or output.parent.exists():
        raise ValueError(f"reevaluation output already exists: {output.parent}")
    output.parent.mkdir(parents=True)

    from alphahebe.control import PromptPatch, RolePromptTarget, text_digest

    from alphaapollo.applications.optimization.adapters.workflow import (
        WorkflowArtifactAdapter,
        WorkflowEvidenceCollector,
    )

    arm_index = {(arm.experiment, arm.pair, arm.method): arm for arm in arms}
    prompts = {key: _checkpoint_prompts(arm) for key, arm in arm_index.items()}
    configs = {key: _load_arm_config(arm) for key, arm in arm_index.items()}
    with output.open("x", encoding="utf-8") as handle:
        for item in schedule:
            key = (item.experiment, item.pair, item.method)
            resolved = configs[key]
            candidate_id = (
                f"{item.sequence_index:03d}-{item.experiment}-p{item.pair}-"
                f"{item.method}-{item.checkpoint}-r{item.repeat}"
            )
            run_config = _with_runtime_seed(resolved.search.run_config, item.seed)
            artifacts = WorkflowArtifactAdapter(run_config)
            prompt = prompts[key][item.checkpoint]
            version = artifacts.materialize(
                artifacts.seed_version,
                PromptPatch(
                    target=RolePromptTarget(resolved.mutable_role),
                    before_digest=text_digest(
                        artifacts.read_prompt(
                            artifacts.seed_version,
                            RolePromptTarget(resolved.mutable_role),
                        )
                    ),
                    after_text=prompt,
                    method_id="reevaluation",
                ),
                candidate_id,
            )
            collector = WorkflowEvidenceCollector(
                artifacts,
                run_config,
                output_root=root / "reevaluation/runs",
            )
            record = asdict(item) | {"candidate_id": candidate_id}
            record["arm_root"] = str(item.arm_root)
            try:
                evidence = collector.collect(version, candidate_id)
                record.update(
                    sum_radii=float(evidence.score or 0.0),
                    valid=bool(evidence.successes and all(evidence.successes)),
                    error=None,
                    evidence=asdict(evidence),
                )
            except Exception as exc:  # noqa: BLE001 - failed attempts remain outcomes
                record.update(
                    sum_radii=0.0,
                    valid=False,
                    error=f"{type(exc).__name__}: {exc}",
                    evidence=None,
                )
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
    return output


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    generate_parser = commands.add_parser("generate", help="write the frozen 16-arm design")
    generate_parser.add_argument("--root", type=Path, required=True)
    generate_parser.add_argument("--base-url", required=True)
    generate_parser.add_argument("--sandbox-image", default="alphaapollo-circle-packing:py311")
    run_parser = commands.add_parser("run", help="execute the 16 search arms serially")
    run_parser.add_argument("manifest", type=Path)
    run_parser.add_argument("--dry-run", action="store_true")
    reevaluate_parser = commands.add_parser("reevaluate", help="run 240 reevaluations")
    reevaluate_parser.add_argument("manifest", type=Path)
    reevaluate_parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "generate":
        path = generate(args.root, base_url=args.base_url, sandbox_image=args.sandbox_image)
    elif args.command == "run":
        run_search(args.manifest, dry_run=args.dry_run)
        path = args.manifest
    else:
        path = run_reevaluation(args.manifest, dry_run=args.dry_run)
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
