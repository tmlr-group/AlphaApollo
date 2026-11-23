"""One persistent evaluator, one qpool hold; never releases on an empty queue."""

import fcntl
import getpass
import json
import os
import shutil
import subprocess
import time
import uuid
import xml.etree.ElementTree as ET
from pathlib import Path

import coordination
from gpu_ownership import classify, identity
from queue_state import atomic, digest, eligible_gpu
from worker_sandbox import command

R = Path(__file__).resolve().parent
REASON = os.environ.get("FLASHINFER_QPOOL_REASON", "")
HOST = os.environ.get("FLASHINFER_QPOOL_HOST", "")
USER = getpass.getuser()
COORD = None


def qpool(*args):
    p = subprocess.run(
        [os.environ.get("QPOOL_CLI", "qpool"), "--json", *args],
        capture_output=True,
        text=True,
        timeout=920 if args[0] == "request" else 25,
    )
    if p.returncode:
        raise RuntimeError("qpool failed: " + p.stderr[-1000:])
    return json.loads(p.stdout)


def owned_holds(host, user=USER):
    return [
        g
        for g in host["gpus"]
        if g.get("hold", {}).get("user") == user
        and g["hold"].get("reason")
        in ({m["reason"] for m in COORD["members"]} if COORD else {REASON})
        and not g.get("reserved")
    ]


def acquisition_decision(pending, host, mine, state, now):
    if not pending:
        return "idle_keep_hold"
    if owned_holds(host):
        return "reuse"
    if mine.get("gpus"):
        return "wait_existing_request"
    if state.get("request_pending") and now - state["request_pending"]["time"] < 960:
        return "reconcile_request"
    if COORD:
        if now - state.get("last_request_failure", 0) < 60:
            return "backoff"
    elif now - state.get("last_request", 0) < 300:
        return "backoff"
    return "request"


def inventory():
    gpus = []
    for node in ET.fromstring(
        subprocess.check_output(["nvidia-smi", "-q", "-x"], text=True, timeout=10)
    ).findall("gpu"):
        proc = node.find("processes")
        if proc is None or (proc.text or "").strip() in ("N/A", "Not Supported"):
            raise RuntimeError("No GPU process inventory")
        gpus.append(
            {
                "index": int(node.findtext("minor_number")),
                "uuid": node.findtext("uuid"),
                "name": node.findtext("product_name"),
                "memory_used": int(node.findtext("fb_memory_usage/used").split()[0]),
                "memory_total": int(node.findtext("fb_memory_usage/total").split()[0]),
                "processes": [int(p.findtext("pid")) for p in proc.findall("process_info")],
            }
        )
    return gpus


def stop(child):
    if child.poll() is None:
        child.terminate()
        try:
            child.wait(timeout=8)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait(timeout=8)


def event(kind, **kw):
    with (R / "events.jsonl").open("a") as f:
        f.write(json.dumps({"time": time.time(), "kind": kind, **kw}) + "\n")


def run_phase(attempt, gpu, state, assets, script, cache):
    with (attempt / (script + ".log")).open("ab") as log:
        child = subprocess.Popen(
            command(R, attempt, gpu, assets, script=script, reference_cache=cache),
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        state["active"]["phase"] = script
        state["active"]["process"] = identity(child.pid)
        atomic(R / "state.json", state)
        atomic(attempt / (script + ".process.json"), state["active"]["process"])
        interruption = None
        try:
            while True:
                try:
                    current = next(g for g in inventory() if g["uuid"] == gpu["uuid"])
                    others = [
                        (pid, classify(pid, child.pid)[0])
                        for pid in current["processes"]
                        if classify(pid, child.pid)[0] not in ("owned", "gone")
                    ]
                    if others:
                        interruption = {"kind": "contention", "processes": others}
                        break
                except Exception as e:
                    interruption = {"kind": "monitor_unavailable", "error": repr(e)}
                    break
                if child.poll() is not None:
                    break
                state["heartbeat"] = time.time()
                atomic(R / "state.json", state)
                time.sleep(2)
        finally:
            stop(child)
    return child.returncode, interruption


def execute(path, gpu, state):
    payload = json.loads(path.read_text())
    ident = digest(payload)
    assert ident == path.stem
    attempt = R / "attempts" / ident / uuid.uuid4().hex
    attempt.mkdir(parents=True)
    atomic(attempt / "job.json", payload)
    atomic(attempt / "assignment.json", {"gpu": gpu, "host": HOST, "qpool_reason": REASON})
    state["active"] = {"job": ident, "attempt": str(attempt)}
    atomic(R / "state.json", state)
    # Fresh qpool ownership plus physical inventory immediately before CUDA startup.
    host = next(h for h in qpool("gpu")["hosts"] if h["host"] == HOST)
    assert any(g["uuid"] == gpu["uuid"] for g in owned_holds(host)), (
        "qpool hold expired before scoring"
    )
    current = next(g for g in inventory() if g["uuid"] == gpu["uuid"])
    if not eligible_gpu(current) or current["processes"] or current["memory_used"] >= 500:
        return
    assets = json.loads((R / "assets.json").read_text())
    cache = R / "reference-cache"
    cache.mkdir(exist_ok=True)
    # Candidate processes never see a writable copy of the persistent cache.
    staged = attempt / "reference-stage"
    shutil.copytree(cache, staged, ignore=shutil.ignore_patterns("*.tmp"))
    code, interruption = run_phase(attempt, gpu, state, assets, "prepare_reference.py", staged)
    if not interruption and code == 0 and (attempt / "preparation.json").exists():
        receipt = json.loads((attempt / "preparation.json").read_text())
        for key in receipt["keys"]:
            if len(key) != 64 or any(c not in "0123456789abcdef" for c in key):
                raise RuntimeError("Invalid prepared cache key")
            entry = json.loads((staged / (key + ".json")).read_text())
            if digest(entry["identity"]) != key:
                raise RuntimeError("Prepared cache identity mismatch")
            # Keep transient files outside the shared cache, including during
            # rolling upgrades where an older reader still copies that directory.
            publication = attempt / "cache-publication" / (key + ".json")
            atomic(publication, entry)
            os.replace(publication, cache / publication.name)
        directory = os.open(str(cache), os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
        code, interruption = run_phase(attempt, gpu, state, assets, "score_one.py", cache)
    if interruption:
        atomic(attempt / "interruption.json", interruption)
        event("candidate_requeued", job=ident, **interruption)
        return
    if code or not (attempt / "result.json").exists():
        answer = {
            "status": "blocked",
            "error": {
                "exit": code,
                "attempt": str(attempt),
                "reason": "scorer infrastructure/engineering failure, not a candidate zero",
            },
        }
    else:
        result = json.loads((attempt / "result.json").read_text())
        result["resource_assignment"] = {
            "host": HOST,
            "gpu": gpu,
            "attempt": str(attempt),
            "qpool_reason": REASON,
        }
        answer = {"status": "complete", "result": result}
    atomic(R / "outbox" / path.name, answer)
    event("candidate_finished", job=ident, status=answer["status"])


def main():
    global COORD
    COORD = coordination.load(os.environ.get("FLASHINFER_QUEUE_GROUP"), R, REASON)
    if not REASON or not HOST:
        raise ValueError("Set FLASHINFER_QPOOL_REASON and FLASHINFER_QPOOL_HOST")
    os.umask(0o077)
    lock = (R / "worker.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    state = json.loads((R / "state.json").read_text()) if (R / "state.json").exists() else {}
    old = (state.get("active") or {}).get("process")
    if old and identity(old["pid"]) == old:
        raise RuntimeError("Prior owned scorer still exists; refusing overlapping execution")
    state["active"] = None
    while True:
        try:
            pending = [
                p
                for p in sorted((R / "inbox").glob("*.json"), key=lambda p: p.stat().st_mtime)
                if not (R / "outbox" / p.name).exists()
            ]
            state.update(
                heartbeat=time.time(),
                pending=len(pending),
                active=None,
                policy="qpool_auto_expiry_no_proactive_release",
            )
            if not pending:
                state["stage"] = "idle_keep_hold"
                atomic(R / "state.json", state)
                time.sleep(15)
                continue
            selected = None
            with coordination.guard(COORD, "allocation.lock") as acquired:
                if not acquired:
                    state["stage"] = "wait_allocator"
                    atomic(R / "state.json", state)
                    time.sleep(2)
                    continue
                report = qpool("gpu")
                host = next(h for h in report["hosts"] if h["host"] == HOST)
                assert host.get("reachable", True)
                mine = qpool("mine")
                atomic(
                    R / "pool-observation.json", {"time": time.time(), "host": host, "mine": mine}
                )
                waiting = coordination.waiting_higher_priority(COORD, R)
                decision = acquisition_decision(pending, host, mine, state, time.time())
                if waiting and decision == "request":
                    decision = "yield_to_priority"
                state["stage"] = decision
                atomic(R / "state.json", state)
                if decision == "request":
                    state["request_pending"] = {"time": time.time(), "reason": REASON}
                    state["last_request"] = time.time()
                    atomic(R / "state.json", state)
                    try:
                        answer = qpool("request", "1", "--reason", REASON, "--min", "30")
                        if not answer.get("ok"):
                            state.pop("request_pending", None)
                            raise RuntimeError("qpool rejected request: " + str(answer))
                    except Exception:
                        state["last_request_failure"] = time.time()
                        atomic(R / "state.json", state)
                        raise
                    state.pop("last_request_failure", None)
                    state.pop("error", None)
                    event("request_response", answer=answer)
                    state.pop("request_pending", None)
                    atomic(R / "state.json", state)
                elif decision == "reuse":
                    state.pop("request_pending", None)
                    held = {g["uuid"] for g in owned_holds(host)}
                    available = [
                        g
                        for g in inventory()
                        if g["uuid"] in held
                        and eligible_gpu(g)
                        and not g["processes"]
                        and g["memory_used"] < 500
                    ]
                    available = coordination.select_available(available, waiting)
                    if available:
                        selected = available[0]
            if selected:
                with coordination.guard(COORD, "gpu-" + selected["uuid"] + ".lock") as acquired:
                    if acquired:
                        execute(pending[0], selected, state)
            time.sleep(15)
        except Exception as e:
            event("worker_error", error=repr(e))
            state["error"] = repr(e)
            state["heartbeat"] = time.time()
            atomic(R / "state.json", state)
            time.sleep(30)


if __name__ == "__main__":
    main()
