"""Run paired, label-free Chat Completions episodes using canonical Bio tools and STATE."""

from __future__ import annotations

import argparse
import copy
import csv
import json
import os
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack, contextmanager
from pathlib import Path
from urllib.request import Request, urlopen

from agent_prompt import agent_interface, episode_tools, prompt_source_digests, system_prompt
from experiment_assets import load_assets
from experiment_config import (
    chat_completions_url,
    digest,
    load_recipe,
    require,
    save,
    sha,
    validate_scores,
)


def capture_size(value, limit, *, indentation=0):
    """Count actual serialized capture bytes before retaining or publishing them."""
    total = 1 + indentation  # save() appends a newline.
    for chunk in json.JSONEncoder(indent=2, allow_nan=False).iterencode(value):
        total += len(chunk.encode()) + chunk.count("\n") * indentation
        require(total <= limit, "Bio captured content exceeds its byte budget")
    return total


def capture_envelope(receipt, units, episodes, *, revision, preflight_sha):
    return {
        "schema_version": 2,
        "content_version": 1,
        "capture_revision": revision,
        "status": "complete",
        "preflight_sha256": preflight_sha,
        "preflight_content": copy.deepcopy(receipt),
        "readout_prechecks": {unit["unit_id"]: unit["readout_precheck"] for unit in units},
        "episodes": sorted(episodes, key=lambda row: row["episode"]),
        "benchmark_grade": "not_run",
    }


def publish_capture(root, value):
    from alphadiana.bio.content import APOLLO_CAPTURE_MAX_BYTES

    destinations = [root / "predictions.reference.json", root / "predictions.lock.json"]
    require(not any(path.exists() for path in destinations), "capture is already published")
    temporary = [root / (".capture-" + uuid.uuid4().hex + ".tmp") for _ in destinations]
    try:
        with ExitStack() as stack:
            streams = [
                stack.enter_context(
                    os.fdopen(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "wb")
                )
                for path in temporary
            ]
            size = 1  # Final newline, matching the existing JSON writer.
            for chunk in json.JSONEncoder(indent=2, allow_nan=False).iterencode(value):
                payload = chunk.encode()
                size += len(payload)
                require(
                    size <= APOLLO_CAPTURE_MAX_BYTES, "Bio captured content exceeds its byte budget"
                )
                for stream in streams:
                    stream.write(payload)
            for stream in streams:
                stream.write(b"\n")
        # Both files receive the same producer values; the complete lock is last.
        temporary[0].chmod(0o400)
        # Claim the reference exclusively. A concurrent writer cannot replace it.
        os.link(temporary[0], destinations[0])
        try:
            os.link(temporary[1], destinations[1])
        except BaseException:
            destinations[0].unlink()
            raise
    finally:
        for path in temporary:
            path.unlink(missing_ok=True)


class ToolBudget:
    """Count attempts before validation, including rejection, failure and replay."""

    def __init__(self, limit):
        self.limit, self.used = limit, 0

    def charge(self):
        require(self.used < self.limit, "50-tool attempt budget exhausted")
        self.used += 1


def reserve_input_tokens(messages, tools, previous_prompt_tokens=None, prefix_count=0):
    """Use settled prefix usage, reserving UTF-8 bytes for newly appended messages."""
    if previous_prompt_tokens is None:
        payload = {"messages": messages, "tools": tools}
        framing = 512 * (len(messages) + len(tools))
        settled = 0
    else:
        payload = messages[prefix_count:]
        framing = 512 * (len(messages) - prefix_count + 1)
        settled = previous_prompt_tokens
    return settled + len(json.dumps(payload, ensure_ascii=False).encode()) + framing


def reserve_final_turn(input_bound, output_limit, remaining_tokens):
    """Stop exploration before another request would consume the final-turn reserve."""
    return remaining_tokens < 2 * (input_bound + output_limit)


def execute_attempt(
    executor,
    request,
    context,
    budget,
    recipe,
    candidates,
    allowed,
    *,
    charged=False,
    state_candidates=None,
):
    if not charged:
        budget.charge()
    if request.tool_id not in allowed:
        return {"error": "tool_not_allowed"}, 2
    args = request.arguments
    if request.tool_id in {"differential_expression", "pathway_enrich"}:
        if (
            type(args.get("top_n")) is not int
            or not 1 <= args["top_n"] <= recipe.tools.analysis_top_n
        ):
            return {"error": "set explicit top_n between 1 and 5 for bounded analysis results"}, 2
    if request.tool_id == "state_predict":
        ids = args.get("candidate_ids", [])
        if (
            not isinstance(ids, list)
            or not 1 <= len(ids) <= recipe.state.append_candidates
            or not all(isinstance(gene, str) for gene in ids)
            or not set(ids) <= set(candidates)
        ):
            return {"error": "STATE append requires at most five frozen TEST candidates"}, 2
        supported = set(candidates if state_candidates is None else state_candidates)
        unsupported = [gene for gene in ids if gene not in supported]
        if unsupported:
            return {
                "error": "STATE does not support these candidates",
                "candidate_ids": unsupported,
            }, 2
    if request.tool_id == "bio_database_retrieve":
        ids = args.get("candidate_ids", [])
        if (
            not isinstance(ids, list)
            or not 1 <= len(ids) <= recipe.database.max_candidates
            or not all(isinstance(gene, str) for gene in ids)
            or not set(ids) <= set(candidates)
            or args.get("max_records_per_candidate", recipe.database.max_records)
            != recipe.database.max_records
        ):
            return {"error": "database query exceeds the frozen scope or record budget"}, 2
    response = executor.execute(request, context)
    output = {
        "exit_code": response.exit_code,
        "stdout": response.stdout,
        "stderr": response.stderr,
    }
    if len(json.dumps(output).encode()) > recipe.tools.max_observation_bytes:
        return {"error": "tool observation exceeds configured byte budget"}, 2
    return output, response.exit_code


def state_observation(stdout, *, scout=False):
    """Retain all purchased effects; keep transport metadata and full ledger local."""
    body = json.loads(stdout)
    data = body["result"]
    output = {
        key: data[key]
        for key in (
            "effects",
            "effect_semantics",
            "score_direction",
            "response_manifest_artifact_id",
            "predicted_cells_artifact_id",
            "remaining_budget",
        )
        if key in data
    }
    if not scout:
        output["cumulative_evidence_for_this_call"] = {
            gene: data["cumulative_evidence"][gene] for gene in data["effects"]
        }
    return output


def make_executor(
    recipe, unit, hallmark, method, episode, run, gpu_lock, db_config, state_runtime=None
):
    from alphaapollo.domains.bio.tools import (
        create_analysis_sandbox_suite,
        create_response_matrix_sandbox,
    )
    from alphaapollo.domains.bio.tools.analysis import PathwayEnrichmentProfile
    from alphaapollo.domains.bio.tools.database_retrieval import (
        DatabaseRetriever,
    )
    from alphaapollo.domains.bio.tools.scientific import (
        BioScientificToolExecutor,
    )
    from alphaapollo.tool_execution import ArtifactStore
    from examples.bio.adaptive_vc import (
        AdaptiveVCBudget,
        AdaptiveVCBudgetLedger,
        AdaptiveVCPredictor,
    )

    store = ArtifactStore(run / "artifacts")
    matrix = store.ref(
        store.put(
            unit["files"]["train_prediction"].read_bytes(),
            type_="application/x-anndata+h5ad",
            created_by="released-STATE-TRAIN",
        )
    )
    # Released TRAIN predictions are common evidence, not purchased TEST outputs.
    public_manifest = {
        "kind": "state_response",
        "data": {
            "origin": "released_STATE_TRAIN",
            "candidate_ids": unit["public_train"],
            "candidate_count": len(unit["public_train"]),
            "predicted_cells_artifact_id": matrix.id,
        },
    }
    manifest = store.ref(
        store.put(
            json.dumps(public_manifest).encode(),
            type_="application/vnd.alphaapollo.bio.state-response+json",
            created_by="released-STATE-TRAIN",
        )
    )
    analysis = unit["analysis"]
    suite = create_analysis_sandbox_suite(
        image=analysis.image,
        artifact_store=store,
        pathway_profile=PathwayEnrichmentProfile(**analysis.pathway_profile),
        candidate_column=analysis.candidate_column,
        cell_context_column=analysis.cell_context_column,
        control_label=analysis.control_label,
        max_result_bytes=analysis.max_result_bytes,
    )
    matrix_sandbox = create_response_matrix_sandbox(image=analysis.image, artifact_store=store)
    allowed = list(recipe.tools.common)
    predictor, basal_ref, ledger = denied_state, None, None
    if method == "agent_state":
        state_candidates = unit.get("state_candidates", unit["candidates"])
        allowed += recipe.tools.state_extra
        calls = 1 + recipe.state.append_rounds
        seeds = tuple(int(digest([episode, "STATE", i])[:8], 16) for i in range(calls))
        quantum = recipe.state.scout_cells_per_candidate
        budget = AdaptiveVCBudget(
            len(state_candidates) * quantum
            + recipe.state.append_rounds * recipe.state.append_candidates * quantum,
            calls,
            quantum * calls,
            seeds,
        )
        ledger = AdaptiveVCBudgetLedger(
            run / "state-budget.json",
            budget=budget,
            candidates=state_candidates,
            cells_per_candidate=quantum,
        )
        ledger.initialize()
        tsv = run / "candidates.tsv"
        with tsv.open("w", newline="") as f:
            writer = csv.writer(f, delimiter="\t")
            writer.writerow(["perturbation", "num_cells"])
            writer.writerows((gene, quantum) for gene in state_candidates)
        binding = run / "state-binding.yaml"
        import yaml

        binding.write_text(yaml.safe_dump(unit["model"].binding.model_dump(mode="json")))
        native = AdaptiveVCPredictor(
            artifact_store=store,
            basal_path=unit["files"]["basal"],
            candidate_tsv=tsv,
            gpu=unit["gpu"],
            binding_path=binding,
            ledger=ledger,
            target_mapping=unit["readout"]["mappings"][hallmark],
            state_runtime=state_runtime,
        )
        basal_ref = native.basal_artifact

        def predictor(**kwargs):
            # Resident models may share a GPU; only one STATE call runs on it.
            with gpu_lock:
                return native(**kwargs)

    executor = BioScientificToolExecutor(
        artifact_store=store,
        state_predictor=predictor,
        benchmark_validator=denied_state,
        state_revision=unit["model"].binding.checkpoint_sha256,
        benchmark_revision=unit["task"].package.upstream_revision,
        frozen_candidate_ids=tuple(dict.fromkeys(unit["candidates"] + unit["public_train"])),
        ranking_candidate_ids=unit.get("state_candidates", unit["candidates"])
        if method == "agent_state"
        else unit["candidates"],
        state_basal_artifact=basal_ref,
        allowed_tool_ids=allowed,
        granted_artifacts=(matrix, manifest),
        analysis_sandbox_suite=suite,
        response_matrix_sandbox=matrix_sandbox,
        database_retriever=DatabaseRetriever(db_config, recipe.database.sources),
    )
    return executor, ledger, manifest.id, set(allowed)


def denied_state(**kwargs):
    raise RuntimeError("capability is not exposed by this experiment")


def run_episode(recipe, runtime, unit, hallmark, method, root, gpu_lock, llm_slots, api_key):
    from alphaapollo.tool_execution import ExecutionContext, ToolRequest

    episode = [unit["unit_id"], hallmark, method, recipe.dataset.repeat_seed]
    run = root / "episodes" / digest(episode)
    run.mkdir(parents=True, exist_ok=False)
    identity = {"episode": episode, "candidate_count": len(unit["candidates"])}
    save(run / "identity.json", identity)
    budget = ToolBudget(recipe.tools.max_attempts)
    stats = {
        **identity,
        "state_coverage": unit.get("state_coverage"),
        "status": "running",
        "requests": [],
        "tool_attempts": [],
        "total_tokens": 0,
    }
    started = time.monotonic()
    try:
        executor, ledger, training_ref, allowed = make_executor(
            recipe,
            unit,
            hallmark,
            method,
            episode,
            run,
            gpu_lock,
            runtime["db_config"],
            runtime.get("state_runtimes", {}).get(unit["unit_id"]),
        )
        tools = episode_tools(executor.catalog, recipe)
        context = ExecutionContext(session_id=digest(episode), branch_id=method)
        examples = sorted(unit["examples"][hallmark], key=lambda r: r["pert"])[
            : recipe.agent.train_examples
        ]
        prompt = {
            "task": (
                "Rank every candidate for signed perturbation effect on the given Hallmark; "
                "higher is better."
            ),
            "cell": unit["cell"],
            "hallmark": hallmark,
            "candidates": unit["candidates"],
            "official_TRAIN_examples": examples,
            "public_TRAIN_response_manifest_artifact_id": training_ref,
            "tool_budget": recipe.tools.max_attempts,
            "state_append_budget": recipe.state.append_rounds if ledger else 0,
        }
        if ledger:
            state_candidates = unit.get("state_candidates", unit["candidates"])
            prompt["state_coverage"] = unit.get(
                "state_coverage",
                {
                    "status": "complete",
                    "supported_candidate_ids": state_candidates,
                    "unsupported_candidate_ids": [],
                    "warning": None,
                },
            )
            # Coordinator scout is a separate STATE purchase, outside the 50 Agent attempts.
            save(
                run / "scout.json",
                {"state": "started", "candidate_ids": state_candidates},
            )
            scout = executor.execute(
                ToolRequest(
                    call_id="coordinator-scout",
                    tool_id="state_predict",
                    arguments={"candidate_ids": state_candidates},
                ),
                context,
            )
            save(
                run / "scout.json",
                {
                    "state": "completed" if scout.exit_code == 0 else "failed",
                    "exit_code": scout.exit_code,
                    "stdout": scout.stdout,
                    "stderr": scout.stderr,
                    "seconds_since_start": time.monotonic() - started,
                },
            )
            require(scout.exit_code == 0, "initial STATE scout failed")
            prompt["initial_scout"] = state_observation(scout.stdout, scout=True)
        messages = [
            {
                "role": "system",
                "content": system_prompt(recipe, state_enabled=ledger is not None),
            },
            {"role": "user", "content": json.dumps(prompt)},
        ]
        save(run / "model-input.json", {"messages": messages, "tools": tools})
        save(run / "messages.json", messages)
        token_used = 0
        previous_prompt_tokens, prefix_count = None, 0
        for turn in range(recipe.agent.max_llm_requests):
            input_bound = reserve_input_tokens(
                messages, tools, previous_prompt_tokens, prefix_count
            )
            input_bound += len(json.dumps(recipe.agent.request_options).encode()) + 512
            request_room = min(
                recipe.agent.max_request_tokens,
                recipe.agent.max_episode_tokens - token_used,
            )
            output_limit = min(recipe.agent.max_output_tokens, request_room - input_bound)
            require(
                output_limit > 0,
                "token budget cannot admit another request; complete output missing",
            )
            final_only = (
                budget.used >= budget.limit
                or turn == recipe.agent.max_llm_requests - 1
                or reserve_final_turn(
                    input_bound,
                    output_limit,
                    recipe.agent.max_episode_tokens - token_used,
                )
            )
            if final_only:
                body_note = {
                    "role": "user",
                    "content": (
                        "Exploration is complete for this budget. Return all final "
                        "candidate scores using the existing evidence."
                    ),
                }
                # Small fixed instruction; reserve its bytes before API I/O.
                note_bound = len(json.dumps(body_note).encode()) + 512
                output_limit = min(output_limit, request_room - input_bound - note_bound)
                require(output_limit > 0, "final instruction cannot fit within token budget")
                messages.append(body_note)
                input_bound += note_bound
            body = {
                **recipe.agent.request_options,
                "model": recipe.agent.model,
                "messages": messages,
                "tools": tools,
                "tool_choice": "none" if final_only else "auto",
                recipe.agent.output_token_field: output_limit,
            }
            # Exact JSON payload only: authentication headers never enter trajectories.
            save(run / f"request-{turn}.json", body)
            save(run / "messages.json", messages)
            t0 = time.monotonic()
            save(
                run / "inflight.json",
                {
                    "request": turn,
                    "reserved_tokens": input_bound + output_limit,
                    "known_tokens_used": token_used,
                    "state": "unknown_until_response",
                },
            )
            request = Request(
                chat_completions_url(runtime["api_base"]),
                data=json.dumps(body).encode(),
                headers={
                    "Authorization": "Bearer " + api_key,
                    "Content-Type": "application/json",
                },
            )
            with (
                llm_slots,
                urlopen(request, timeout=recipe.agent.timeout_seconds) as response,
            ):
                raw = response.read()
                (run / f"api-{turn}.raw").write_bytes(raw)
                result = json.loads(raw)
            save(run / f"api-{turn}.json", result)
            usage = result["usage"]
            previous_prompt_tokens = usage.get("prompt_tokens")
            prefix_count = len(messages)
            token_used += usage["total_tokens"]
            stats["requests"].append({"seconds": time.monotonic() - t0, "usage": usage})
            stats["total_tokens"] = token_used
            require(
                usage["total_tokens"] <= recipe.agent.max_request_tokens
                and token_used <= recipe.agent.max_episode_tokens,
                "provider usage exceeds reserved token budget",
            )
            save(
                run / "inflight.json",
                {"request": turn, "state": "settled", "known_tokens_used": token_used},
            )
            message = result["choices"][0]["message"]
            messages.append(message)  # Preserve provider-returned fields across tool turns.
            save(run / "messages.json", messages)
            calls = message.get("tool_calls") or []
            if not calls:
                require(
                    result["choices"][0]["finish_reason"] == "stop",
                    "truncated final answer",
                )
                scores = validate_scores(
                    json.loads(message["content"])["scores"], unit["candidates"]
                )
                save(run / "scores.json", scores)
                stats.update(
                    status="completed",
                    seconds=time.monotonic() - started,
                    scores_sha256=sha(run / "scores.json"),
                    state_ledger=ledger.snapshot() if ledger else None,
                )
                save(run / "receipt.json", stats)
                from alphadiana.bio.content import APOLLO_EPISODE_MAX_BYTES

                captured = {
                    "episode": episode,
                    "directory": run.name,
                    "receipt_sha256": sha(run / "receipt.json"),
                    "receipt_content": copy.deepcopy(stats),
                    "scores_content": dict(scores),
                }
                capture_size(captured, APOLLO_EPISODE_MAX_BYTES)
                return captured
            require(
                len(calls) <= budget.limit - budget.used,
                "tool batch exceeds the remaining attempt budget",
            )
            # Several requested tools are executed serially; every call consumes budget.
            for call in calls:
                function = call["function"]
                tool_started = time.monotonic()
                budget.charge()
                trace_path = run / f"tool-{budget.used}.json"
                save(
                    trace_path,
                    {"request_turn": turn, "call": call, "state": "started"},
                )
                try:
                    arguments = json.loads(function["arguments"])
                    require(isinstance(arguments, dict), "tool arguments must be an object")
                    request = ToolRequest(
                        call_id=call["id"],
                        tool_id=function["name"],
                        arguments=arguments,
                    )
                except (ValueError, TypeError):
                    output, exit_code = {"error": "invalid_json_arguments"}, 2
                else:
                    output, exit_code = execute_attempt(
                        executor,
                        request,
                        context,
                        budget,
                        recipe,
                        unit["candidates"],
                        allowed,
                        charged=True,
                        state_candidates=unit.get("state_candidates", unit["candidates"]),
                    )
                tool_seconds = time.monotonic() - tool_started
                stats["tool_attempts"].append(
                    {
                        "tool_id": function["name"],
                        "exit_code": exit_code,
                        "seconds": tool_seconds,
                    }
                )
                trace = {
                    "request_turn": turn,
                    "call": call,
                    "output": output,
                    "seconds": tool_seconds,
                    "state": "completed",
                }
                save(trace_path, trace)
                api_output = (
                    state_observation(output["stdout"])
                    if function["name"] == "state_predict" and exit_code == 0
                    else output
                )
                save(trace_path, {**trace, "api_observation": api_output})
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call["id"],
                        "content": json.dumps(api_output),
                    }
                )
                save(run / "messages.json", messages)
                save(run / "receipt.json", stats)
        raise RuntimeError("request budget ended without a complete final prediction")
    except Exception as exc:
        stats.update(
            status="failed",
            seconds=time.monotonic() - started,
            reason=str(exc),
            counted_tool_attempts=budget.used,
        )
        save(run / "receipt.json", stats)
        raise


@contextmanager
def execution_failure_record(directory):
    try:
        yield
    except Exception as exc:
        save(directory / "execution-failure.json", {"status": "failed", "reason": str(exc)})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--runtime", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--summary", action="store_true")
    parser.add_argument("--preview-agent", choices=("agent_only", "agent_state"))
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    recipe = load_recipe(args.config)
    if args.preview_agent:
        print(json.dumps(agent_interface(recipe, args.preview_agent), indent=2))
        return
    if args.summary:
        print(
            json.dumps(
                {
                    "cells": recipe.dataset.cells,
                    "hallmarks": 50,
                    "episodes": recipe.episodes,
                    "tool_cap_per_episode": 50,
                    "STATE_calls_per_state_episode": 11,
                    "token_ceiling": recipe.episodes * recipe.agent.max_episode_tokens,
                },
                indent=2,
            )
        )
        return
    require(
        args.runtime is not None and args.out is not None,
        "runtime and output are required",
    )
    args.out.mkdir(parents=True, exist_ok=False)
    try:
        runtime, units, db_config, receipt = load_assets(recipe, args.runtime)
        from alphadiana.bio.content import APOLLO_CAPTURE_MAX_BYTES

        # Account for both decision locations and the fixed attestation fields
        # that main adds before workers start. The final exact check remains.
        static_capture_bytes = (
            capture_size(
                capture_envelope(receipt, units, [], revision="0" * 32, preflight_sha="0" * 64),
                APOLLO_CAPTURE_MAX_BYTES - 4096,
            )
            + 4096
        )
        for unit in units:
            record = unit["readout_precheck"]
            destination = args.out / record["path"]
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = destination.with_suffix(".tmp")
            temporary.write_bytes(unit["precheck_decision_bytes"])
            temporary.replace(destination)
            from alphadiana.data_preprocess.bio.state_readout_precheck import require_json_content

            require_json_content(destination.read_bytes(), record["decision"])
    except Exception as exc:
        save(args.out / "admission.json", {"status": "rejected", "reason": str(exc)})
        raise
    receipt["runner_sha256"] = sha(__file__)
    receipt["agent_interface_sha256"] = digest(
        {m: agent_interface(recipe, m) for m in recipe.methods}
    )
    receipt["implementation_sha256"] = {
        name: sha(Path(__file__).parent / name)
        for name in (
            "experiment_config.py",
            "experiment_assets.py",
            "agent_prompt.py",
        )
    }
    receipt["implementation_sha256"].update(prompt_source_digests())
    receipt["status"] = "admitted"
    save(args.out / "preflight.json", receipt)
    save(args.out / "admission.json", {"status": "admitted"})
    results = []
    with execution_failure_record(args.out), ExitStack() as stack:
        from alphaapollo.domains.bio.tools.state_runtime import (
            ResidentStateRuntime,
            StateExecutionSettings,
        )
        from alphaapollo.tool_execution.sandbox.base import VC_SANDBOX_PROFILE

        settings = StateExecutionSettings.model_validate(runtime.get("state_execution", {}))
        state_runtimes = {}
        if settings.mode != "native":
            for unit in units:
                binding = unit["model"].binding
                state_runtimes[unit["unit_id"]] = stack.enter_context(
                    ResidentStateRuntime(
                        profile=VC_SANDBOX_PROFILE.with_overrides(
                            image=binding.image_reference,
                            gpus=(unit["gpu"],),
                        ),
                        checkpoint_sha256=binding.checkpoint_sha256,
                        model_spec_digest=binding.model_spec_digest,
                        settings=settings,
                    )
                )
        runtime["state_runtimes"] = state_runtimes
        save(
            args.out / "state-runtime.json",
            {
                "schema_version": 2,
                "settings": settings.model_dump(mode="json"),
                "workers": {
                    unit["unit_id"]: {
                        "gpu": unit["gpu"],
                        "manifest": state_runtimes[unit["unit_id"]].manifest,
                    }
                    for unit in units
                    if unit["unit_id"] in state_runtimes
                },
            },
        )
        receipt["state_runtime_sha256"] = sha(args.out / "state-runtime.json")
        receipt["status"] = "preflight_passed"
        save(args.out / "preflight.json", receipt)
        if args.preflight:
            print(json.dumps({"status": "preflight_passed", "episodes": recipe.episodes}))
            return
        api_key = os.environ.get(runtime["api_key_env"])
        require(api_key, "load the API credential into the configured environment variable")
        runtime["db_config"] = db_config
        locks = {unit["gpu"]: threading.Lock() for unit in units}
        slots = threading.Semaphore(recipe.execution.llm_max_inflight)
        pool = stack.enter_context(ThreadPoolExecutor(max_workers=recipe.execution.episode_workers))
        jobs = [
            pool.submit(
                run_episode,
                recipe,
                runtime,
                unit,
                hallmark,
                method,
                args.out,
                locks[unit["gpu"]],
                slots,
                api_key,
            )
            for unit in units
            for hallmark in sorted(unit["rows"])
            for method in recipe.methods
        ]
        from alphadiana.bio.content import APOLLO_CAPTURE_MAX_BYTES

        captured_size = static_capture_bytes
        failures = []
        for job in as_completed(jobs):
            if job.cancelled():
                continue
            try:
                result = job.result()
                # Reserve the extra four-space indentation used by the lock's list.
                captured_size += capture_size(result, APOLLO_CAPTURE_MAX_BYTES, indentation=4) + 1
                require(
                    captured_size <= APOLLO_CAPTURE_MAX_BYTES,
                    "Bio aggregate capture exceeds its byte budget",
                )
                results.append(result)
            except Exception as exc:
                failures.append(str(exc))
                # Stop queued work after the first failure; let active calls finish
                # so their actual consumption and evidence remain recorded.
                for pending in jobs:
                    pending.cancel()
            print(
                f"Completed {len(results)}/{recipe.episodes}; failed {len(failures)}",
                flush=True,
            )
    require(
        not failures and len(results) == recipe.episodes,
        f"experiment incomplete: {len(failures)} failed episodes; no TEST grading permitted",
    )
    prediction_lock = capture_envelope(
        receipt,
        units,
        results,
        revision=uuid.uuid4().hex,
        preflight_sha=sha(args.out / "preflight.json"),
    )
    publish_capture(args.out, prediction_lock)
    print("PASS: complete paired predictions locked; run grade_experiment.py separately")


if __name__ == "__main__":
    os.umask(0o077)
    try:
        main()
    except Exception as exc:
        print(json.dumps({"status": "blocked_or_failed", "reason": str(exc)}))
        raise SystemExit(2) from exc
