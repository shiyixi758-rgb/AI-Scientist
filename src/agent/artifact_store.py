"""Atomic persistence for run-scoped scientific artifacts."""

from __future__ import annotations

import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from agent.config import workspace_dir

_SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")


def canonical_artifact_root() -> Path:
    """Return the canonical artifact root beneath the configured workspace."""
    return workspace_dir() / "artifacts"


class ArtifactStore:
    """Persist JSON artifacts atomically beneath one run directory."""

    def __init__(self, run_id: str, root: Path | None = None) -> None:
        if not _SAFE_ID.fullmatch(run_id):
            raise ValueError("run_id must contain only letters, numbers, '.', '_' or '-'")
        self.run_id = run_id
        self.directory = (root or canonical_artifact_root()) / run_id

    def write(self, name: str, value: Any) -> Path:
        """Serialize an artifact and atomically replace its named JSON file."""
        if not _SAFE_ID.fullmatch(name):
            raise ValueError("artifact name is not safe")
        self.directory.mkdir(parents=True, exist_ok=True)
        payload = _jsonable(value)
        handle, temporary = tempfile.mkstemp(
            dir=self.directory, prefix=f".{name}.", suffix=".tmp"
        )
        target = self.directory / f"{name}.json"
        try:
            with os.fdopen(handle, "w", encoding="utf-8") as stream:
                json.dump(payload, stream, ensure_ascii=False, indent=2, sort_keys=True)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, target)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
        return target


def _jsonable(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value
