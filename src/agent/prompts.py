"""Load required AgentForPaper prompt files."""

from __future__ import annotations

from pathlib import Path

from agent.config import REPO_ROOT


def _read_required(path: Path, description: str) -> str:
    if not path.is_file():
        raise FileNotFoundError(f"Required {description} file not found: {path}")
    return path.read_text(encoding="utf-8")


def load_skill(name: str) -> str:
    """Load a required specialist skill prompt."""
    return _read_required(REPO_ROOT / "skills" / name / "SKILL.md", f"skill '{name}'")


def load_soul() -> str:
    """Load the required supervisor soul prompt."""
    return _read_required(REPO_ROOT / "workspace" / "SOUL.md", "SOUL")
