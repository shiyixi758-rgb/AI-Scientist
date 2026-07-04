"""RAG and code-search tools for LangGraph agents.

These tools call the FastAPI backend's /search endpoint to perform
semantic retrieval over the user's ingested paper library and code repo.

The backend URL is read from the BACKEND_URL environment variable
(default: http://localhost:8000 for local dev).
"""

from __future__ import annotations

import os

import httpx
from langchain_core.tools import tool

_BACKEND_URL = os.environ.get("BACKEND_URL", "http://localhost:8000")
_TIMEOUT = 30.0


def _fmt_results(results: list[dict], collection: str) -> str:
    """Format search results as a readable string for the agent."""
    if not results:
        return f"No relevant results found in {collection} collection."

    lines = [f"=== Top {len(results)} results from [{collection}] ===\n"]
    for i, r in enumerate(results, 1):
        meta = r.get("metadata", {})
        score = round(1 - r.get("distance", 1.0), 3)

        if collection == "papers":
            header = (
                f"[{i}] Paper: {meta.get('title', 'Unknown')} "
                f"| Section: {meta.get('section', '')} "
                f"| Similarity: {score}"
            )
        else:
            header = (
                f"[{i}] File: {meta.get('file_path', '')} "
                f"| Function: {meta.get('function_name', '')} "
                f"| Lines {meta.get('line_start', '')}-{meta.get('line_end', '')} "
                f"| Similarity: {score}"
            )
            if meta.get("todos"):
                header += f"\n    TODOs: {meta['todos']}"

        lines.append(header)
        lines.append(r.get("content", "")[:600])
        lines.append("")

    return "\n".join(lines)


@tool
def rag_search(query: str, n: int = 5) -> str:
    """Search the user's LOCAL PAPER LIBRARY for content semantically similar to the query.

    Use this tool when:
    - The user asks about papers in their personal library
    - You need to find which stored paper discusses a specific method/concept
    - Building evidence chains from existing papers (Scenario 5)
    - Helping new users understand which papers underpin their codebase (Scenario 6)

    Args:
        query: A natural language description of what to find (method, concept, topic).
        n: Number of top results to return (default 5, max 20).

    Returns:
        Formatted list of matching paper sections with title, section name, and snippet.
    """
    try:
        with httpx.Client(timeout=_TIMEOUT) as client:
            resp = client.get(
                f"{_BACKEND_URL}/search",
                params={"query": query, "collection": "papers", "n": min(n, 20)},
            )
            resp.raise_for_status()
            data = resp.json()
    except httpx.ConnectError:
        return (
            "Cannot reach the paper library backend. "
            "Make sure the backend server is running at "
            f"{_BACKEND_URL} and papers have been ingested."
        )
    except Exception as exc:
        return f"RAG search error: {exc}"

    return _fmt_results(data.get("results", []), "papers")


@tool
def code_search(query: str, n: int = 5) -> str:
    """Search the user's LOCAL CODE REPOSITORY for functions/snippets related to the query.

    Use this tool when:
    - The user asks what a piece of their code does / which paper it implements
    - Tracing old code to its paper reference (Scenario 1)
    - Finding TODOs in the codebase that a new paper might address (Scenario 3)
    - Analyzing cross-domain transfer feasibility (Scenario 2)
    - Diagnosing where a bug might originate (Scenario 7)

    Args:
        query: A description of the functionality or algorithm you're looking for.
        n: Number of top results to return (default 5, max 20).

    Returns:
        Formatted list of matching functions with file path, line numbers, docstring, and TODOs.
    """
    try:
        with httpx.Client(timeout=_TIMEOUT) as client:
            resp = client.get(
                f"{_BACKEND_URL}/search",
                params={"query": query, "collection": "code", "n": min(n, 20)},
            )
            resp.raise_for_status()
            data = resp.json()
    except httpx.ConnectError:
        return (
            "Cannot reach the code library backend. "
            "Make sure the backend server is running and a repo has been ingested via /ingest/repo."
        )
    except Exception as exc:
        return f"Code search error: {exc}"

    return _fmt_results(data.get("results", []), "code")


@tool
def recommend_papers(query: str, n: int = 5) -> str:
    """Get paper recommendations from the user's library ranked by relevance to a query.

    Use this tool when the user wants personalized paper suggestions from THEIR OWN LIBRARY.
    Different from arxiv_search (which searches the internet) — this searches locally stored papers.

    Args:
        query: What the user is working on or interested in.
        n: Number of recommendations (default 5).

    Returns:
        Ranked list of papers with similarity scores.
    """
    try:
        with httpx.Client(timeout=_TIMEOUT) as client:
            resp = client.get(
                f"{_BACKEND_URL}/recommend",
                params={"query": query, "n": min(n, 20)},
            )
            resp.raise_for_status()
            data = resp.json()
    except httpx.ConnectError:
        return "Cannot reach the recommendation backend. Check that the backend is running."
    except Exception as exc:
        return f"Recommendation error: {exc}"

    recs = data.get("recommendations", [])
    if not recs:
        return "No papers found in the local library. Upload some PDFs first."

    lines = ["=== Paper Recommendations from Your Library ===\n"]
    for i, r in enumerate(recs, 1):
        lines.append(
            f"[{i}] {r.get('title', 'Unknown')} "
            f"(relevance: {r.get('score', 0):.3f})"
        )
        lines.append(f"    Section matched: {r.get('section', '')}")
        lines.append(f"    Snippet: {r.get('snippet', '')[:250]}")
        lines.append("")
    return "\n".join(lines)
