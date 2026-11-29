"""Task-owned immutable assertion receipts; Diana reviews and official scores stay separate."""

import hashlib
import json

from alphacore.artifacts.schemas import ArtifactRef
from alphacore.artifacts.store import ArtifactStore

from alphaapollo.reasoning.verification import VerificationRequest
from alphaapollo.reasoning.verification.artifact_claims import CHECKER_ID, recompute, validate_plan
from alphaapollo.reasoning.verification.deterministic import (
    DeterministicVerifier,
    PersistedDeterministicChecker,
)
from alphaapollo.reasoning.verification.witness import WitnessRecorder
from alphaapollo.task_service.errors import RequestError
from alphaapollo.task_service.storage import atomic_json, read_json


def canonical(value):
    return json.dumps(
        value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    )


class WitnessBlobs:
    """Adapt the canonical Core artifact store to the existing verifier contract."""

    def __init__(self, root):
        self.store = ArtifactStore(root)

    def put_blob(self, content, **metadata):
        return self.store.ref(self.store.put(content, **metadata))

    def get_blob(self, ref):
        return self.store.get(ref)


def _request(task_id, artifact_id, content, plan, operation_id):
    return VerificationRequest(
        request_id=operation_id,
        problem=canonical(plan),
        candidate=content.decode("utf-8"),
        candidate_ref=f"{task_id}/{artifact_id}",
    )


def submit(service, task_id, body, resolve):
    if not isinstance(body, dict) or set(body) != {
        "artifact_id",
        "expected_sha256",
        "claims",
        "budget",
    }:
        raise RequestError(
            "invalid_verification", "Choose an artifact digest, claims and explicit budget."
        )
    try:
        plan = validate_plan({k: body[k] for k in ("claims", "budget")})
        if not isinstance(body["artifact_id"], str) or not isinstance(body["expected_sha256"], str):
            raise ValueError("artifact and digest must be text")
        with service.lock:
            task = service.view(task_id)
            if task["status"] != "completed":
                raise RequestError(
                    "incomplete_evidence", "Only completed task artifacts can be checked.", 409
                )
            if body["artifact_id"] not in task["artifacts"][:32]:
                raise RequestError(
                    "unknown_artifact", "Choose an artifact within the listed inspection scope."
                )
            content = resolve(body["artifact_id"])
            digest = hashlib.sha256(content).hexdigest()
            if digest != body["expected_sha256"]:
                raise RequestError(
                    "stale_verification",
                    "Artifact changed. Select its current bytes before checking.",
                    409,
                )
            if len(content) > plan["budget"]["max_bytes"]:
                raise ValueError("artifact exceeds the declared byte budget")
            operation_id = hashlib.sha256(
                canonical({"task_id": task_id, **body}).encode()
            ).hexdigest()
            folder = service.state / "verification" / task_id
            folder.mkdir(parents=True, exist_ok=True, mode=0o700)
            path = folder / f"{operation_id}.json"
            if path.exists():
                return view(service, task_id, resolve)
            if len(list(folder.glob("*.json"))) >= 32:
                raise ValueError("task assertion history is limited to 32 immutable receipts")
            request = _request(task_id, body["artifact_id"], content, plan, operation_id)
            blobs = WitnessBlobs(folder / "witnesses")
            snapshot = blobs.put_blob(
                content, type_="text/plain", created_by="task_service.artifact_claims"
            )
            checker = PersistedDeterministicChecker(recompute, store=blobs, checker_id=CHECKER_ID)
            result = DeterministicVerifier(checker).verify(request)
            if result.witness is None:
                raise ValueError("checker did not persist valid evidence")
            witness = checker.recorder.read(result.witness, request=request)
            record = {
                "id": operation_id,
                "task_id": task_id,
                "artifact_id": body["artifact_id"],
                "artifact_sha256": digest,
                "artifact_snapshot": snapshot.model_dump(mode="json"),
                "plan": plan,
                "witness": result.witness.reference.model_dump(mode="json"),
                "result": witness["details"],
                "certified": False,
            }
            atomic_json(path, record)
            return view(service, task_id, resolve)
    except OSError as exc:
        raise RequestError(
            "artifact_unavailable", "Artifact is unavailable; no check was accepted.", 409
        ) from exc
    except (ValueError, TypeError, UnicodeError) as exc:
        raise RequestError("invalid_verification", str(exc)) from exc


def view(service, task_id, resolve):
    with service.lock:
        task = service.view(task_id)
        artifacts, contents = [], {}
        for artifact_id in task["artifacts"][:32]:
            try:
                content = resolve(artifact_id)
                content.decode("utf-8")
                if len(content) > 65536:
                    continue
                contents[artifact_id] = content
                artifacts.append(
                    {
                        "id": artifact_id,
                        "sha256": hashlib.sha256(content).hexdigest(),
                        "bytes": len(content),
                    }
                )
            except (OSError, ValueError, TypeError, UnicodeError, RequestError):
                continue
        folder = service.state / "verification" / task_id
        receipts = []
        if folder.exists():
            for path in sorted(folder.glob("*.json"))[:32]:
                try:
                    row = read_json(folder, path.name)
                    plan = validate_plan(row["plan"])
                    ref = ArtifactRef.model_validate(row["witness"])
                    blobs = WitnessBlobs(folder / "witnesses")
                    recorder = WitnessRecorder(blobs, checker_id=CHECKER_ID)
                    snapshot = blobs.get_blob(ArtifactRef.model_validate(row["artifact_snapshot"]))
                    if hashlib.sha256(snapshot).hexdigest() != row["artifact_sha256"]:
                        raise ValueError("artifact snapshot does not match its receipt")
                    document = recorder.read(
                        ref,
                        request=_request(task_id, row["artifact_id"], snapshot, plan, row["id"]),
                    )
                    # Receipt metadata is checked against the content-addressed witness.
                    candidate = document["candidate"]
                    expected = hashlib.sha256(
                        canonical(
                            {
                                "task_id": task_id,
                                "artifact_id": row["artifact_id"],
                                "expected_sha256": row["artifact_sha256"],
                                **plan,
                            }
                        ).encode()
                    ).hexdigest()
                    if (
                        row["id"] != expected
                        or path.stem != expected
                        or row["task_id"] != task_id
                        or candidate["request_id"] != expected
                        or candidate["candidate_ref"] != f"{task_id}/{row['artifact_id']}"
                        or candidate["candidate_sha256"] != row["artifact_sha256"]
                        or document["details"] != row["result"]
                    ):
                        raise ValueError("receipt differs from its verified witness")
                    content = contents.get(row["artifact_id"])
                    current = (
                        content is not None
                        and hashlib.sha256(content).hexdigest() == row["artifact_sha256"]
                    )
                    if current:
                        recorder.read(
                            ref,
                            request=_request(task_id, row["artifact_id"], content, plan, expected),
                        )
                    receipts.append(
                        {**row, "status": "current" if current else "stale", "certified": False}
                    )
                except (OSError, ValueError, TypeError, KeyError):
                    receipts.append(
                        {
                            "id": path.stem,
                            "status": "invalid",
                            "message": "Saved receipt or witness is unavailable or changed; "
                            "retained unchanged.",
                        }
                    )
        return {
            "artifacts": artifacts,
            "receipts": receipts,
            "artifact_coverage": {
                "registered": len(task["artifacts"]),
                "listed": len(artifacts),
                "inspection_limit": 32,
            },
            "scope": "Explicit text assertions only; human labels and official scoring "
            "remain in Diana.",
        }
