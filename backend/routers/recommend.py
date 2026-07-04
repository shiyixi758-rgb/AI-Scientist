"""Paper recommendation router.

Ranks the user's ingested papers by similarity to:
  1. Their code repository (TODOs + function docstrings)
  2. A free-text query (e.g., from the chat panel)
"""

from __future__ import annotations

from fastapi import APIRouter, Query, HTTPException

from services.embedder import aembed_text
from services.chroma_store import search_collection, list_papers

router = APIRouter(prefix="/recommend", tags=["recommend"])


@router.get("")
async def recommend(
    query: str = Query(..., min_length=2, description="Topic or code snippet"),
    n: int = Query(5, ge=1, le=20),
):
    """Return the top-n papers most semantically similar to the query.

    Useful for:
    - Scenario 3: rank today's arXiv feed against the user's code context
    - Scenario 8: innovation self-check against the user's own library
    """
    try:
        embedding = await aembed_text(query)
    except Exception as exc:
        raise HTTPException(502, f"Embedding API error: {exc}") from exc

    results = search_collection("papers", embedding, n_results=n)

    # De-duplicate by paper_id (keep highest-scoring chunk per paper)
    seen: dict[str, dict] = {}
    for r in results:
        pid = r["metadata"].get("paper_id", "unknown")
        if pid not in seen or r["distance"] < seen[pid]["distance"]:
            seen[pid] = r

    recommendations = []
    for r in sorted(seen.values(), key=lambda x: x["distance"]):
        recommendations.append(
            {
                "paper_id": r["metadata"].get("paper_id"),
                "title": r["metadata"].get("title"),
                "section": r["metadata"].get("section"),
                "snippet": r["content"][:300],
                "score": round(1 - r["distance"], 4),  # cosine similarity
            }
        )

    return {"query": query, "recommendations": recommendations}
