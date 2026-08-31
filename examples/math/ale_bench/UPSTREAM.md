# ALE-Bench upstream boundary

This adapter targets [SakanaAI/ALE-Bench](https://github.com/SakanaAI/ALE-Bench) at
commit `f7d927906dc1dcd860ee086e4560d576438b1354`. Its source code is Apache-2.0.
The separate [ALE-Bench dataset](https://huggingface.co/datasets/SakanaAI/ALE-Bench)
is CC BY-ND 4.0, so neither the task archives nor generated judge assets are
vendored here.

Download the official dataset first. `load_tasks()` expects its
`problem_ids.txt` and `<task_id>.zip` files, records SHA-256 digests for the
catalog, task statement, and each archive, and exposes only public problem text
plus a self-contained C++20 submission contract. Private seeds and judge data
stay upstream.

Real scoring requires release `v1.6.1` of the separately installed official
`ale_bench` package and its documented Docker images. The adapter checks the
package's actual `__version__` before starting a session and records that version
in every successful result, so a different local toolkit cannot be reported as
the audited release. Configure the verifier with `data_dir` and the audited
`source_revision`; `lite_version`, `evaluation_split`, `judge_version`,
`num_workers`, and `reuse_containers` are optional. The adapter loads the full
catalog from `data_dir` by default; explicit lite mode reads
`problem_ids_lite.txt`. It binds every request to those digests and temporarily
sets `ALE_BENCH_DATA` to the same directory while starting the official session.

Each request gets its own session, so the native Workflow batch path can score
different tasks without sharing judge state. Public feedback retains the
official absolute score, while private evaluation uses estimated leaderboard
performance. Valid minimizing scores are negated so the common `score` is always
higher-is-better. Rejected or internally failed submissions have no common score;
their official result remains in `metrics`.
