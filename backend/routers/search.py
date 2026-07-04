"""Semantic search router — used by LangGraph agent tools."""

from __future__ import annotations

from fastapi import APIRouter, Query, HTTPException

from services.embedder import aembed_text
from services.chroma_store import search_collection, list_papers

router = APIRouter(prefix="/search", tags=["search"])


@router.get("")
async def semantic_search(
    query: str = Query(..., min_length=2),
    collection: str = Query("papers", pattern="^(papers|code)$"),
    n: int = Query(5, ge=1, le=20),
):
    """Embed the query and return the top-n closest chunks.

    Used by the rag_search and code_search LangGraph tools.
    """
    try:
        embedding = await aembed_text(query)
    except Exception as exc:
        raise HTTPException(502, f"Embedding API error: {exc}") from exc

    results = search_collection(collection, embedding, n_results=n)
    return {"query": query, "collection": collection, "results": results}


@router.get("/papers")
async def get_papers():
    """List all ingested papers (for graph visualisation)."""
    return {"papers": list_papers()}
