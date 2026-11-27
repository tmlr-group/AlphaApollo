"""Explicit project notes using Apollo's existing immutable memory contract."""

import json

from alphacore.memory.interface import (
    MemoryEntry,
    MemoryKind,
    MemoryLifetime,
    MemoryProvenance,
    MemoryScope,
    canonical_entry_id,
)

from alphaapollo.task_service.storage import atomic_json, read_json
from alphaapollo.task_service.tasks.recovery import digest


class ProjectNotes:
    def __init__(self, state):
        self.root = state / ".project-notes"
        self.root.mkdir(mode=0o700, exist_ok=True)

    def scope(self, project):
        return MemoryScope(namespace_id=digest(project), task_id="approved-notes", run_id="gui")

    def read(self, project):
        path = self.root / (digest(project) + ".json")
        if not path.exists():
            return {}
        try:
            raw = read_json(path.parent, path.name)
            if (
                not isinstance(raw, dict)
                or raw.get("version") != 1
                or not isinstance(raw.get("entries"), dict)
                or len(raw["entries"]) > 32
            ):
                raise ValueError("Invalid note index")
            result = {}
            for key, value in raw["entries"].items():
                entry = MemoryEntry.model_validate_json(json.dumps(value))
                if key != canonical_entry_id(entry) or not entry.visible_to(self.scope(project)):
                    raise ValueError("Note identity or project scope differs")
                if len(entry.content) > 600:
                    raise ValueError("Note exceeds size limit")
                result[key] = entry
            return result
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                "Project memory is unreadable; restore its index before retrieval."
            ) from exc

    def write(self, project, entries):
        atomic_json(
            self.root / (digest(project) + ".json"),
            {"version": 1, "entries": {k: v.model_dump(mode="json") for k, v in entries.items()}},
        )

    def save(self, project, conversation, content):
        if not isinstance(content, str) or not content.strip() or len(content) > 600:
            raise ValueError("Enter an approved project note of 1–600 characters.")
        entries = self.read(project)
        entry = MemoryEntry(
            kind=MemoryKind.CLAIM,
            content=content,
            scope=self.scope(project),
            provenance=MemoryProvenance(actor_id="workbench-user", source_event_id=conversation),
            lifetime=MemoryLifetime.PERSISTENT,
        )
        identity = canonical_entry_id(entry)
        if len(entries) >= 32 and identity not in entries:
            raise ValueError("Project note limit reached (32); remove an unused note first.")
        entries[identity] = entry
        self.write(project, entries)
        return identity

    def remove(self, project, identity):
        entries = self.read(project)
        if identity not in entries:
            raise ValueError("Project note is missing or already removed; refresh the list.")
        del entries[identity]
        self.write(project, entries)

    def selected(self, project, identities):
        entries = self.read(project)
        if any(key not in entries for key in identities):
            raise ValueError("Selected memory is missing; exclude it and save context settings.")
        return [{"id": key, "entry": entries[key].model_dump(mode="json")} for key in identities]
