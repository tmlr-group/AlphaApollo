"""One per-chain evolution loop; agent adapters retain native generation semantics."""

import fcntl
import hashlib
import json
from pathlib import Path

from flashinfer_bench.tools.evaluation.queue_state import atomic


def immutable(path, value):
    if path.exists():
        if json.loads(path.read_text()) != value:
            raise ValueError(f"Conflicting persisted identity: {path}")
    else:
        atomic(path, value)


def run_chain(adapter, root):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=adapter.resume)
    with (root / "controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        immutable(root / "manifest.json", adapter.manifest())
        records = []
        try:
            adapter.start(root)
            for number in range(1, adapter.config["rounds"] + 1):
                adapter.check_stop(root)
                folder = adapter.folder(root, number)
                folder.mkdir(parents=True, exist_ok=adapter.resume)
                if not adapter.continue_round(number, folder):
                    break
                adapter.check_stop(root)
                request = adapter.prepare(number, folder)
                result_path = folder / "result.json"
                if not result_path.exists():
                    source, generation = adapter.generate(request, folder)
                    candidate = folder / "candidate.py"
                    if candidate.exists() and candidate.read_text() != source:
                        raise ValueError("Candidate changed")
                    candidate.write_text(source)
                    result = adapter.evaluate(source, folder, generation)
                    record = {
                        "round": number,
                        "source_sha256": hashlib.sha256(source.encode()).hexdigest(),
                        **adapter.record(source, generation, result, folder),
                    }
                    immutable(result_path, record)
                record = json.loads(result_path.read_text())
                source = (folder / "candidate.py").read_text()
                if (
                    record["round"] != number
                    or hashlib.sha256(source.encode()).hexdigest() != record["source_sha256"]
                ):
                    raise ValueError("History source/round differs from recorded candidate")
                adapter.accept(number, source, record)
                records.append(record)
                atomic(root / "status.json", {"stage": "round_completed", "completed": number})
            return adapter.finish(root, records)
        except Exception as error:
            adapter.failed(root, records, error)
            raise
        finally:
            adapter.close()


class AgentAdapter:
    resume = False

    def continue_round(self, number, folder):
        return True

    def manifest(self):
        task = vars(self.task) if not isinstance(self.task, dict) else self.task
        return {"config": self.config, "task": task}

    def folder(self, root, number):
        return root / f"round-{number:02d}"

    def check_stop(self, root):
        if (root / "STOP").exists():
            raise RuntimeError("Operator requested stop at a round boundary")

    def close(self):
        pass

    def failed(self, root, records, error):
        atomic(
            root / "status.json",
            {"stage": "blocked", "completed": len(records), "error": str(error)},
        )
