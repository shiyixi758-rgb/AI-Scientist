"""AgentForPaper FastAPI Backend.

Endpoints:
  POST /ingest/pdf          — upload PDF, parse + embed in background
  POST /ingest/repo         — analyze local or GitHub Python repo
  GET  /search?query=&collection= — semantic search (papers / code)
  GET  /search/papers       — list all ingested papers
  GET  /recommend?query=    — rank papers by similarity to query
  GET  /graph/list          — list knowledge graphs
  GET  /graph/{name}        — load a graph
  POST /graph/{name}/node   — add/update a node
  POST /graph/{name}/edge   — add an edge
  PUT  /graph/{name}        — replace entire graph
  GET  /profile             — get USER.md
  PATCH /profile            — update USER.md
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

load_dotenv(_REPO_ROOT / ".env")

from routers import graph, ingest, profile, recommend, search

app = FastAPI(
    title="AgentForPaper Backend",
    description="PDF ingestion, code analysis, semantic search, and knowledge graph APIs.",
    version="0.1.0",
)

# CORS — allow the Next.js dev server and Vercel deployments
_ALLOWED_ORIGINS = os.environ.get(
    "ALLOWED_ORIGINS",
    "http://localhost:3000,https://*.vercel.app",
).split(",")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # tightened in production via ALLOWED_ORIGINS env var
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(ingest.router)
app.include_router(search.router)
app.include_router(recommend.router)
app.include_router(graph.router)
app.include_router(profile.router)


@app.get("/health")
def health():
    return {"status": "ok"}
