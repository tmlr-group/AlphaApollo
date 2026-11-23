# Native Diana Direct, iterative FlashInfer example

One native `DirectLLMAgent.solve` call per round, no model tools. Three tasks ×
seeds 0/1/2 × ten rounds. Each chain advances immediately after its own score;
there is no generation-wide or round-wide barrier. This is not equal inference
compute to Pi with up to 128 interactions per round.

Use the same frozen Diana, dataset and scoring environment as your comparison.
Copy `config.example.json` outside the checkout and replace its placeholder
paths. Provide an operator-owned sandbox launcher receiving the round folder;
it runs `generate.py ROUND` with only input/config writable output and a
credential-free local relay (including `/tokenize`). Do not expose scorer data,
reference solutions, credentials, or the scoring queue to generation. The Python
runner itself is an orchestrator, not a sandbox installer. Do not run generated
candidate code on the orchestration host.

```sh
python prepare_grid.py /path/to/config.json /path/to/new-grid
python runner.py /path/to/grid/chain/config.json /path/to/frozen-task.json /path/to/grid/chain/run
```

Launch the nine listed chains independently in your process supervisor. Reuse a
completed pilot by keeping its original output directory/config, not copying it
into a new run identity. Existing manifests must match exactly. Interrupted model
calls require diagnosis, not automatic resampling. Queue errors retain the
candidate. These examples use official 3 warmups / 100 iterations / 5 trials.
The default recipe does not relax official tolerances.

CPU contracts: `python -m unittest discover -s . -p 'test_*.py'` from this directory.
A passing fake-provider contract is not a new live-model or GPU validation.

For the separately approved GEMM tolerance experiment, add `--custom-gemm` to
`prepare_grid.py`. Only GEMM chains receive `atol=0.0625`, `rtol=0.01`, and
`required_matched_ratio=1.0`. This is **not the official default protocol**.
The evaluator rejects this override for other task IDs, records old/effective
configuration, and includes the effective config in reference-cache identity.
Do not pool these runs with default-tolerance results or claim that tolerance
acceptance proves the candidate's mathematical correctness.

To recover a diagnosed infrastructure failure, use
`python recovery.py ROOT ROUND generation|scoring --reason DESCRIPTION`.
Completed candidate outcomes cannot be retried through this command. It archives
failed-attempt evidence, keeps the logical round, and creates a distinct scoring
request on retry. The runner never automatically resamples failures. See
`python recovery.py --help` for exact arguments.
