"""Resolve native Direct VLA scheduling for Diana's single batch invocation."""

import json
from contextlib import contextmanager
from dataclasses import replace


def configure_execution(config, concurrency):
    """Select existing safe shards without changing the benchmark protocol."""
    if type(concurrency) is not int or concurrency < 1:
        raise ValueError("concurrency must be a positive integer")
    if config.driver.type != "direct" or config.workflow is not None or config.memory:
        raise ValueError("Direct VLA batch execution requires a Direct recipe")
    episode_shards = concurrency > 1 and config.evaluation_profile.benchmark in {
        "libero",
        "liberopro",
    }
    timeout = config.execution.job_timeout_s or 172800
    resolved = replace(
        config,
        execution=replace(
            config.execution,
            engine="harness",
            concurrency=concurrency,
            resume=False,
            parallel_unit="episode" if episode_shards else "task",
            episode_assignment="shuffled" if episode_shards else "contiguous",
            worker_timeout_s=timeout if episode_shards else None,
            task_timeout_s=timeout if concurrency > 1 and not episode_shards else None,
        ),
    )

    if (
        config.evaluation_profile.benchmark == "robodojo"
        and config.deployment is not None
        and config.deployment.type == "robodojo_native"
    ):
        options = dict(config.deployment.options)
        options["shared"] = True
        port = options["port"]
        options.setdefault("harness_port", port + 1 if port < 65535 else port - 1)
        endpoint = f"ws://127.0.0.1:{options['harness_port']}"
        if config.execution.harness_endpoint not in {None, endpoint}:
            raise ValueError(
                "execution.harness_endpoint conflicts with the managed RoboDojo service"
            )
        resolved = replace(
            resolved,
            deployment=replace(config.deployment, options=options),
            execution=replace(resolved.execution, harness_endpoint=endpoint),
        )
    return resolved


@contextmanager
def policy_service(config, directory):
    """One batch owns one managed service; workers only attach to it."""
    deployment = config.deployment
    if (
        deployment is None
        or deployment.type != "openpi"
        or deployment.options.get("lifecycle") != "managed"
    ):
        yield config
        return
    from alphaapollo.workflows.setup.robotics import deployment as services

    benchmark = config.evaluation_profile.benchmark
    identity, _ = services._openpi_adapter_for_benchmark(
        benchmark,
        source_revision=deployment.options.get("expected", {}).get("openpi_source_revision"),
    )
    options = dict(deployment.options)
    port = options["port"]
    options.setdefault("harness_port", port + 1 if port < 65535 else port - 1)
    spec = services._openpi_deployment_spec(
        replace(deployment, options=options), adapter_identity=identity, benchmark=benchmark
    )
    host = f"[{spec.host}]" if ":" in spec.host else spec.host
    endpoint = f"ws://{host}:{spec.harness_port}"
    if config.execution.harness_endpoint not in {None, endpoint}:
        raise ValueError("execution.harness_endpoint conflicts with the managed OpenPI service")
    external = {
        k: v
        for k, v in options.items()
        if k
        not in {
            "checkpoint",
            "source_checkout",
            "shutdown_timeout_s",
            "harness_port",
            "max_batch",
            "window_ms",
            "cuda_visible_devices",
        }
    }
    external["lifecycle"] = "external"
    attached = replace(
        config,
        deployment=replace(deployment, options=external),
        execution=replace(config.execution, harness_endpoint=endpoint),
    )
    owned = services._start_managed_openpi(spec, stats_output=directory / "policy_stats.json")
    assert owned is not None
    receipt = directory / "policy_service.json"
    try:
        owned.wait_ready(spec.host, spec.port, spec.startup_timeout_s)
        receipt.write_text(
            json.dumps(
                dict(
                    lifecycle="batch_owned",
                    pid=owned.process.pid,
                    benchmark=benchmark,
                    max_batch=spec.max_batch,
                    code_identity=dict(owned.code_identity),
                ),
                indent=2,
            )
        )
        yield attached
    finally:
        owned.close()
