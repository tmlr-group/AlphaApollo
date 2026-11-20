"""Legacy evaluator and reset-replay diagnostics, outside the native worker entry."""

from alphaapollo.domains.robotics.planning import RoboticsEvaluator


def evaluate_job(job):
    assignment = job.assignment
    indices = tuple(sorted((*assignment.indices, *assignment.reset_only_indices)))
    episodes = [job.episodes[index] for index in indices]
    with job.open_resources() as resources:
        RoboticsEvaluator(
            method=resources.evaluation_method,
            activate_backend=resources.activate_backend,
            load_cached=lambda index, spec: None,
            persist=lambda index, spec, result, elapsed: job.storage.persist(
                indices[index], spec, result, elapsed
            ),
            fatal_error=lambda: resources.fatal_error,
            invalid_episode_retries=0,
            numpy_seed=job.config.evaluation_profile.numpy_seed,
            finish_episode=resources.finish_episode,
        ).evaluate(
            episodes,
            reset_prefix=[job.episodes[index] for index in assignment.reset_prefix_indices],
            reset_only_indices=tuple(
                i for i, index in enumerate(indices) if index in assignment.reset_only_indices
            ),
        )
