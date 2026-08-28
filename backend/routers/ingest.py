"""Ingest router — PDF upload and repository analysis."""

from __future__ import annotations

import hashlib
import shutil
import tempfile
from pathlib import Path

from fastapi import APIRouter, BackgroundTasks, HTTPException, UploadFile, File
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from agent.config import uploads_dir
from services.pdf_parser import parse_pdf
from services.code_analyzer import analyze_repo, extract_searchable_chunks
from services.embedder import aembed_texts
from services.chroma_store import upsert_paper, upsert_code_chunks

router = APIRouter(prefix="/ingest", tags=["ingest"])

# Temp staging area for uploaded PDFs
_UPLOAD_DIR = uploads_dir()
_UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


# ── PDF ingestion ──────────────────────────────────────────────────────────────

async def _ingest_pdf_background(tmp_path: Path, original_name: str) -> None:
    """Parse, embed, and store a PDF (runs in background)."""
    parsed = parse_pdf(tmp_path)

    paper_id = hashlib.sha1(parsed["title"].encode()).hexdigest()[:16]

    # Build section list — always include abstract as first chunk
    sections = [
        {"title": "abstract", "content": parsed["abstract"], "page": 1}
    ]
    sections.extend(parsed["page_chunks"])

    texts = [s["content"] for s in sections]
    embeddings = await aembed_texts(texts)

    upsert_paper(
        paper_id=paper_id,
        title=parsed["title"],
        sections=sections,
        embeddings=embeddings,
        year="",
        file_path=str(tmp_path),
    )


@router.post("/pdf")
async def ingest_pdf(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
):
    """Upload a PDF file. Returns immediately; ingestion runs in background."""
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(400, "Only PDF files are accepted.")

    # Save to disk first
    safe_name = Path(file.filename).name
    dest = _UPLOAD_DIR / safe_name
    content = await file.read()
    dest.write_bytes(content)

    # Quick parse for immediate response (title + abstract only)
    try:
        parsed = parse_pdf(dest)
    except Exception as exc:
        raise HTTPException(422, f"PDF parse failed: {exc}") from exc

    paper_id = hashlib.sha1(parsed["title"].encode()).hexdigest()[:16]

    # Full embedding + storage in background
    background_tasks.add_task(_ingest_pdf_background, dest, file.filename)

    return {
        "status": "queued",
        "paper_id": paper_id,
        "title": parsed["title"],
        "abstract": parsed["abstract"][:400],
        "num_pages": parsed["num_pages"],
        "node": {
            "id": paper_id,
            "type": "paper",
            "data": {
                "label": parsed["title"],
                "abstract": parsed["abstract"][:300],
                "year": "",
                "file_path": str(dest),
            },
        },
    }


# ── Repository ingestion ───────────────────────────────────────────────────────

class RepoRequest(BaseModel):
    path: str | None = None       # local directory path
    github_url: str | None = None # public GitHub URL


async def _ingest_repo_background(repo_path: Path) -> None:
    analyses = analyze_repo(repo_path)
    all_chunks = []
    for analysis in analyses:
        all_chunks.extend(extract_searchable_chunks(analysis))

    if not all_chunks:
        return

    texts = [c["text"] for c in all_chunks]
    embeddings = await aembed_texts(texts)
    upsert_code_chunks(all_chunks, embeddings)


@router.post("/repo")
async def ingest_repo(req: RepoRequest, background_tasks: BackgroundTasks):
    """Analyze a local directory or public GitHub repo."""
    if req.path:
        repo_path = Path(req.path)
        if not repo_path.exists():
            raise HTTPException(404, f"Path not found: {req.path}")
    elif req.github_url:
        try:
            import git
        except ImportError:
            raise HTTPException(500, "gitpython not installed; use a local path instead.")
        tmp_dir = Path(tempfile.mkdtemp())
        try:
            git.Repo.clone_from(req.github_url, tmp_dir, depth=1)
        except Exception as exc:
            raise HTTPException(422, f"Git clone failed: {exc}") from exc
        repo_path = tmp_dir
    else:
        raise HTTPException(400, "Provide either 'path' or 'github_url'.")

    # Quick scan for immediate response
    py_count = sum(1 for _ in repo_path.rglob("*.py"))

    background_tasks.add_task(_ingest_repo_background, repo_path)

    repo_id = hashlib.sha1(str(repo_path).encode()).hexdigest()[:12]
    return {
        "status": "queued",
        "repo_id": repo_id,
        "repo_path": str(repo_path),
        "python_files_found": py_count,
        "node": {
            "id": repo_id,
            "type": "code",
            "data": {
                "label": repo_path.name,
                "path": str(repo_path),
                "python_files": py_count,
            },
        },
    }
