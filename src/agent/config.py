"""Canonical filesystem paths shared by the agent and backend."""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def _resolve_env_path(name: str, default: Path) -> Path:
    raw = os.environ.get(name)
    path = Path(raw).expanduser() if raw else default
    if not path.is_absolute():
        path = REPO_ROOT / path
    return path.resolve()


def workspace_dir() -> Path:
    """Return the canonical user-data directory."""
    return _resolve_env_path("WORKSPACE_DIR", REPO_ROOT / "data")


def chroma_dir() -> Path:
    """Return the canonical Chroma persistence directory."""
    return _resolve_env_path("CHROMA_DIR", workspace_dir() / ".chroma")


def graphs_dir() -> Path:
    """Return the agent-generated evolution graph directory."""
    return workspace_dir() / "graphs"


def uploads_dir() -> Path:
    """Return the persistent PDF upload directory."""
    return workspace_dir() / "uploads"
