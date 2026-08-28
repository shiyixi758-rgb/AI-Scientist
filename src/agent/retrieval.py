"""Production retrieval adapters for the hypothesis evidence curator."""

from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass
from typing import Any, Awaitable, Callable

import httpx

from agent.schemas import EvidenceFact, EvidenceGraph, SourceRecord
from agent.tools.arxiv import _fetch_atom


def _stable_id(prefix: str, *parts: str) -> str:
    digest = hashlib.sha256("\0".join(parts).encode("utf-8")).hexdigest()[:16]
    return f"{prefix}:{digest}"


@dataclass
class LocalRagRetrievalAdapter:
    """Retrieve normalized evidence from the configured local paper backend."""

    backend_url: str | None = None
    client: httpx.AsyncClient | None = None
    max_distance: float = 0.5

    async def retrieve(self, query: str, max_results: int) -> EvidenceGraph:
        base_url = (
            self.backend_url
            or os.environ.get("BACKEND_URL")
            or "http://localhost:8000"
        ).rstrip("/")
        if self.client is None:
            async with httpx.AsyncClient(timeout=30) as client:
                response = await client.get(
                    f"{base_url}/search",
                    params={
                        "query": query,
                        "collection": "papers",
                        "n": min(max_results, 20),
                    },
                )
        else:
            response = await self.client.get(
                f"{base_url}/search",
                params={
                    "query": query,
                    "collection": "papers",
                    "n": min(max_results, 20),
                },
            )
        response.raise_for_status()
        return _local_results_to_graph(
            response.json().get("results", []),
            query=query,
            max_distance=self.max_distance,
        )


@dataclass
class ArxivRetrievalAdapter:
    """Retrieve normalized evidence through the shared arXiv Atom client."""

    client: httpx.AsyncClient | None = None
    fetcher: Callable[..., Awaitable[list[dict[str, Any]]]] = _fetch_atom
    min_term_coverage: float = 0.4

    async def retrieve(self, query: str, max_results: int) -> EvidenceGraph:
        papers = await self.fetcher(
            {
                "search_query": f"all:{query}",
                "max_results": min(max_results, 20),
                "sortBy": "relevance",
                "sortOrder": "descending",
            },
            client=self.client,
        )
        sources = []
        facts = []
        for paper in papers:
            relevance = _term_coverage(
                query,
                f"{paper.get('title', '')} {paper.get('abstract', '')}",
            )
            if relevance < self.min_term_coverage:
                continue
            arxiv_id = paper["arxiv_id"]
            source_id = f"arxiv:{arxiv_id}"
            sources.append(
                SourceRecord(
                    source_id=source_id,
                    source_type="arxiv",
                    title=paper["title"],
                    url=paper["url"],
                    identifier=arxiv_id,
                    authors=paper.get("authors", []),
                    year=paper.get("year"),
                    verified=True,
                    metadata={
                        "retrieval_query": query,
                        "relevance_score": relevance,
                    },
                )
            )
            quote = " ".join((paper.get("abstract") or "").split())
            if quote:
                facts.append(
                    EvidenceFact(
                        fact_id=_stable_id("fact", source_id, quote),
                        claim=quote,
                        quote=quote,
                        source_id=source_id,
                        section="abstract",
                        confidence=1.0,
                        extraction_method="arxiv-abstract",
                    )
                )
        return EvidenceGraph(sources=sources, facts=facts)


def default_retrieval_adapters() -> dict[str, Any]:
    """Construct production adapters without performing retrieval."""
    return {
        "local_rag": LocalRagRetrievalAdapter(),
        "arxiv": ArxivRetrievalAdapter(),
    }


def _term_coverage(query: str, text: str) -> float:
    stop_words = {
        "a",
        "an",
        "and",
        "for",
        "in",
        "of",
        "on",
        "or",
        "the",
        "to",
        "with",
    }
    query_terms = {
        token
        for token in re.findall(r"[a-z0-9]+", query.casefold())
        if len(token) > 1 and token not in stop_words
    }
    if not query_terms:
        return 1.0
    text_terms = set(re.findall(r"[a-z0-9]+", text.casefold()))
    return len(query_terms & text_terms) / len(query_terms)


def _local_results_to_graph(
    results: list[dict[str, Any]],
    *,
    query: str = "",
    max_distance: float = 0.5,
) -> EvidenceGraph:
    sources: dict[str, SourceRecord] = {}
    facts: dict[str, EvidenceFact] = {}
    for result in results:
        distance = float(result.get("distance", 1.0))
        if distance > max_distance:
            continue
        metadata = result.get("metadata") or {}
        content = " ".join((result.get("content") or "").split())
        paper_id = str(metadata.get("paper_id") or "").strip()
        title = str(metadata.get("title") or "").strip()
        if not (paper_id and title and content):
            continue
        source_id = f"local:{paper_id}"
        year_text = str(metadata.get("year") or "")
        year = int(year_text) if year_text.isdigit() else None
        sources[source_id] = SourceRecord(
            source_id=source_id,
            source_type="local_pdf",
            title=title,
            identifier=paper_id,
            year=year,
            verified=True,
            metadata={
                "file_path": metadata.get("file_path", ""),
                "retrieval_query": query,
                "relevance_score": 1.0 - distance,
            },
        )
        section = str(metadata.get("section") or "") or None
        fact_id = _stable_id("fact", source_id, section or "", content)
        page_value = metadata.get("page")
        try:
            page = int(page_value) if page_value is not None else None
        except (TypeError, ValueError):
            page = None
        facts[fact_id] = EvidenceFact(
            fact_id=fact_id,
            claim=content,
            quote=content,
            source_id=source_id,
            section=section,
            page=page if page and page > 0 else None,
            confidence=max(0.0, min(1.0, 1.0 - distance)),
            extraction_method="local-rag",
        )
    return EvidenceGraph(sources=list(sources.values()), facts=list(facts.values()))
