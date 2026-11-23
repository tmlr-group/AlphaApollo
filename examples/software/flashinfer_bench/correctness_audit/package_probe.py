"""Package a diagnostic observer without executing candidate/reference source."""

import argparse
import ast
import hashlib
import json
from pathlib import Path


def package(candidate, payload, output):
    source = Path(candidate).read_bytes()
    if hashlib.sha256(source).hexdigest() != payload["original_sha256"]:
        raise ValueError("Candidate hash mismatch")
    reference = payload["definition"]["reference"]
    if hashlib.sha256(reference.encode()).hexdigest() != payload["reference_sha256"]:
        raise ValueError("Reference hash mismatch")
    if payload.get("reference_reads_inputs_only") is not True:
        raise ValueError("Verify the reference does not mutate its inputs before packaging")
    config = payload["resolved_eval_config"]
    if [config[k] for k in ("warmup_runs", "iterations", "num_trials")] != [3, 100, 5]:
        raise ValueError("Observer call numbers require the 3/100/5 protocol")
    for key in ("task", "method", "seed", "round"):
        if key not in payload:
            raise ValueError("Missing diagnostic identity: " + key)
    suffix = Path(__file__).with_name("observer.py.txt").read_text()
    diagnostic = source + ("\n\n_wpa_payload = " + repr(payload) + "\n" + suffix).encode()
    ast.parse(diagnostic)
    with Path(output).open("xb") as stream:
        stream.write(diagnostic)
    return dict(
        original_sha256=payload["original_sha256"],
        diagnostic_sha256=hashlib.sha256(diagnostic).hexdigest(),
        candidate_prefix_byte_count=len(source),
        timing_valid=False,
        gpu_executed=False,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("payload", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(json.dumps(package(args.candidate, json.loads(args.payload.read_text()), args.output)))
