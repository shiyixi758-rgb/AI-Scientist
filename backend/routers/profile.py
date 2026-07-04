"""User profile router — read/write the USER.md research profile."""

from __future__ import annotations

import os
from pathlib import Path

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

router = APIRouter(prefix="/profile", tags=["profile"])

_WORKSPACE = Path(os.environ.get("WORKSPACE_DIR", "./data"))
_PROFILE_PATH = _WORKSPACE / "USER.md"


class ProfilePatch(BaseModel):
    content: str


@router.get("")
def get_profile():
    """Return the current user research profile (USER.md)."""
    if not _PROFILE_PATH.exists():
        return {"content": ""}
    return {"content": _PROFILE_PATH.read_text(encoding="utf-8")}


@router.patch("")
def update_profile(patch: ProfilePatch):
    """Overwrite the user profile with new content."""
    _WORKSPACE.mkdir(parents=True, exist_ok=True)
    _PROFILE_PATH.write_text(patch.content, encoding="utf-8")
    return {"status": "updated"}
