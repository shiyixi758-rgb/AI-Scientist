"""User profile router — read/write the USER.md research profile."""

from __future__ import annotations

from fastapi import APIRouter
from pydantic import BaseModel

from agent.config import workspace_dir

router = APIRouter(prefix="/profile", tags=["profile"])


class ProfilePatch(BaseModel):
    content: str


@router.get("")
def get_profile():
    """Return the current user research profile (USER.md)."""
    profile_path = workspace_dir() / "USER.md"
    if not profile_path.exists():
        return {"content": ""}
    return {"content": profile_path.read_text(encoding="utf-8")}


@router.patch("")
def update_profile(patch: ProfilePatch):
    """Overwrite the user profile with new content."""
    workspace = workspace_dir()
    workspace.mkdir(parents=True, exist_ok=True)
    (workspace / "USER.md").write_text(patch.content, encoding="utf-8")
    return {"status": "updated"}
