"""Deterministic arXiv reference resolution."""

from __future__ import annotations

import re
import unicodedata
from difflib import SequenceMatcher

import httpx

from agent.schemas import Reference
from agent.tools.arxiv import _fetch_atom

_ARXIV_ID = re.compile(r"^(?:arxiv:)?(\d{4}\.\d{4,5}(?:v\d+)?)$", re.IGNORECASE)
_TITLE_SIMILARITY_THRESHOLD = 0.88


async def resolve_reference(
    identifier_or_title: str,
    *,
    client: httpx.AsyncClient | None = None,
) -> Reference:
    """Resolve one arXiv id or title; never mark a missing result verified."""
    query = identifier_or_title.strip()
    match = _ARXIV_ID.fullmatch(query)
    if match:
        clean_id = match.group(1).split("v")[0]
        params = {"id_list": clean_id, "max_results": 1}
    else:
        clean_id = None
        params = {
            "search_query": f'ti:"{query}"',
            "max_results": 1,
            "sortBy": "relevance",
            "sortOrder": "descending",
        }

    papers = await _fetch_atom(params, client=client)
    if not papers:
        return Reference(
            reference_id=f"arxiv:{clean_id or query}",
            title=query,
            authors=[],
            url=(
                f"https://arxiv.org/abs/{clean_id}"
                if clean_id
                else "https://arxiv.org/"
            ),
            arxiv_id=clean_id,
            verified=False,
        )

    paper = papers[0]
    verified = (
        paper["arxiv_id"] == clean_id
        if clean_id
        else titles_match(query, paper["title"])
    )
    return Reference(
        reference_id=f"arxiv:{paper['arxiv_id']}",
        title=paper["title"],
        authors=paper["authors"],
        year=paper["year"],
        url=paper["url"],
        arxiv_id=paper["arxiv_id"],
        verified=verified,
    )


def normalize_title(title: str) -> str:
    """Normalize title text for deterministic metadata comparison."""
    normalized = unicodedata.normalize("NFKC", title).casefold()
    return " ".join(re.sub(r"[^\w\s]", " ", normalized).split())


def titles_match(requested: str, returned: str) -> bool:
    """Require strong character and token similarity for title verification."""
    left = normalize_title(requested)
    right = normalize_title(returned)
    if not left or not right:
        return False
    ratio = SequenceMatcher(None, left, right).ratio()
    left_tokens = set(left.split())
    right_tokens = set(right.split())
    token_overlap = len(left_tokens & right_tokens) / len(left_tokens | right_tokens)
    return ratio >= _TITLE_SIMILARITY_THRESHOLD and token_overlap >= 0.8
