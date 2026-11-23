"""CPU-only observer contract test with fake tensors; never executes a real candidate."""

import io
import json
import sys
from contextlib import nullcontext, redirect_stdout
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np


class Tensor(np.ndarray):
    @property
    def device(self):
        return "cuda:0"  # metadata only; no CUDA runtime imported

    def data_ptr(self):
        return self.__array_interface__["data"][0]

    def stride(self):
        return tuple(x // self.itemsize for x in self.strides)

    def detach(self):
        return self

    def clone(self):
        return self.copy()


def tensor(x):
    return np.array(x, dtype=np.float32).view(Tensor)


def module(name, **kw):
    m = ModuleType(name)
    for k, v in kw.items():
        setattr(m, k, v)
    sys.modules[name] = m
    return m


class Schema:
    @classmethod
    def model_validate(cls, x):
        return SimpleNamespace(**x)


def norm(definition, value, device):
    return list(value) if isinstance(value, (list, tuple)) else [value]


def errors(output, reference, cfg):
    delta = np.abs(output - reference)
    relative = delta / (np.abs(reference) + 1e-8)
    mask = (delta > cfg.atol) & (relative > cfg.rtol)
    return float(delta.max()), float(relative.max()), bool(mask.any()), float(1 - mask.mean())


module(
    "torch",
    Tensor=Tensor,
    cuda=SimpleNamespace(synchronize=lambda device=None: None),
    no_grad=nullcontext,
    isfinite=np.isfinite,
)
for name in ["flashinfer_bench", "flashinfer_bench.bench", "flashinfer_bench.bench.evaluators"]:
    module(name)
module("flashinfer_bench.bench.config", ResolvedEvalConfig=Schema)
module("flashinfer_bench.bench.utils", compute_error_stats=errors)
module("flashinfer_bench.bench.evaluators.utils", normalize_result=norm)
module("flashinfer_bench.data", Definition=Schema)
suffix = (Path(__file__).parent / "observer.py.txt").read_text()
payload = {
    "task": "toy_readonly_reference",
    "method": "cpu_contract",
    "seed": 0,
    "round": 0,
    "original_sha256": "test",
    "reference_sha256": "test",
    "definition": {
        "inputs": {"A": {}, "B": {}},
        "outputs": {"C": {}},
        "reference": "def run(A, B):\n    return A + B\n",
    },
    "resolved_eval_config": {"atol": 0.01, "rtol": 0.01, "required_matched_ratio": 1.0},
}
inputs = [(tensor([i + 1]), tensor([2])) for i in range(5)]
counts = {id(a): 0 for a, b in inputs}
ptrs = [(a.data_ptr(), b.data_ptr()) for a, b in inputs]


def candidate(A, B):
    counts[id(A)] += 1
    out = (A + B).copy()
    A[:] += 1  # natural mutation must not be reset or hidden by a post-call oracle
    return out


namespace = {"run": candidate, "_wpa_payload": payload}
exec(compile(suffix, "observer", "exec"), namespace)
output = io.StringIO()
with redirect_stdout(output):
    # Native order: all five first-call checks, then each trial's warmups+100 calls.
    for a, b in inputs:
        namespace["run"](a, b)
    for a, b in inputs:
        for _ in range(3 + 100):
            namespace["run"](a, b)
records = [json.loads(line.split(" ", 1)[1]) for line in output.getvalue().splitlines()]
assert len(records) == 10 and all(r["status"] == "passed" for r in records)
assert all(v == 104 for v in counts.values())
assert [(a.data_ptr(), b.data_ptr()) for a, b in inputs] == ptrs
assert [float(a[0]) for a, b in inputs] == [i + 105 for i in range(5)]
assert {(r["native_trial_slot"], r["observed_call"]) for r in records} == {
    (i, c) for i in range(1, 6) for c in [5, 104]
}
# A wrong repeated branch must emit incorrect, not a false pass.
bad_calls = 0
x, y = tensor([10]), tensor([2])


def bad(A, B):
    global bad_calls
    bad_calls += 1
    return A + B if bad_calls < 5 else tensor([0])


namespace = {"run": bad, "_wpa_payload": payload}
exec(compile(suffix, "observer", "exec"), namespace)
bad_log = io.StringIO()
with redirect_stdout(bad_log):
    try:
        for _ in range(5):
            namespace["run"](x, y)
    except RuntimeError as error:
        assert str(error).startswith("WARMED_POLICY_AUDIT_INCORRECT")
    else:
        raise AssertionError("wrong warmed branch was accepted")
assert json.loads(bad_log.getvalue().split(" ", 1)[1])["status"] == "incorrect"
result = {
    "status": "CPU_OBSERVER_CONTRACT_PASS",
    "real_candidates_executed": 0,
    "gpu_calls": 0,
    "native_order_preserved": True,
    "one_original_call_per_native_call": True,
    "five_trial_count5_and104_records": 10,
    "natural_input_mutation_preserved": True,
    "oracle_precedes_current_candidate_mutation": True,
    "wrong_warmed_output_rejected": True,
}
print(json.dumps(result))
