"""Versioned, fail-closed evidence packs for competition demonstrations."""

from __future__ import annotations

import asyncio
import hashlib
import re
from collections.abc import Awaitable, Callable
from typing import Any

import httpx
from pydantic import BaseModel, Field

from agent.config import REPO_ROOT
from agent.schemas import (
    DatasetSpec,
    EvidenceFact,
    EvidenceGraph,
    ResearchBrief,
    SourceRecord,
)
from agent.services.datasets import resolve_dataset
from agent.services.references import titles_match
from agent.tools.arxiv import _fetch_atom

_PACK_ID = re.compile(r"^[a-z0-9][a-z0-9-]*$")
_PACK_ROOT = REPO_ROOT / "evidence_packs"


class CuratedArxivSource(BaseModel):
    """Expected identity for one curated arXiv source."""

    model_config = {"extra": "forbid"}

    identifier: str
    title: str
    pdf_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    evidence_page: int = Field(ge=1)


class EvidencePackManifest(BaseModel):
    """Versioned source and dataset allowlist for one research brief."""

    model_config = {"extra": "forbid"}

    pack_id: str
    version: str
    brief: ResearchBrief
    arxiv_sources: list[CuratedArxivSource] = Field(min_length=1)
    datasets: list[DatasetSpec] = Field(default_factory=list)


def load_evidence_pack_manifest(pack_id: str) -> EvidencePackManifest:
    """Load one repository-controlled pack without allowing path traversal."""
    if not _PACK_ID.fullmatch(pack_id):
        raise ValueError(f"invalid evidence pack id: {pack_id!r}")
    path = _PACK_ROOT / f"{pack_id}.json"
    if not path.is_file():
        raise FileNotFoundError(f"evidence pack not found: {pack_id}")
    manifest = EvidencePackManifest.model_validate_json(
        path.read_text(encoding="utf-8")
    )
    if manifest.pack_id != pack_id:
        raise ValueError("evidence pack id does not match its filename")
    return manifest


async def resolve_evidence_pack(
    pack_id: str,
    brief: ResearchBrief,
    *,
    reference_fetcher: Callable[..., Awaitable[list[dict[str, Any]]]] = _fetch_atom,
    dataset_resolver: Callable[..., Awaitable[DatasetSpec]] = resolve_dataset,
    client: httpx.AsyncClient | None = None,
    verify_pdfs: bool = True,
) -> EvidenceGraph:
    """Resolve every curated source through its official provider or fail."""
    manifest = load_evidence_pack_manifest(pack_id)
    if _normalize(brief.question) != _normalize(manifest.brief.question):
        raise ValueError("evidence pack does not match the supplied research question")

    requested_ids = [source.identifier for source in manifest.arxiv_sources]
    papers = await reference_fetcher(
        {"id_list": ",".join(requested_ids), "max_results": len(requested_ids)},
        client=client,
    )
    papers_by_id = {paper["arxiv_id"]: paper for paper in papers}
    if verify_pdfs:
        if client is None:
            async with httpx.AsyncClient(
                timeout=120,
                follow_redirects=True,
            ) as pdf_client:
                await _verify_pdf_checksums(manifest.arxiv_sources, pdf_client)
        else:
            await _verify_pdf_checksums(manifest.arxiv_sources, client)

    sources: list[SourceRecord] = []
    facts: list[EvidenceFact] = []
    for curated in manifest.arxiv_sources:
        paper = papers_by_id.get(curated.identifier)
        if paper is None or not titles_match(curated.title, paper["title"]):
            raise ValueError(
                f"curated arXiv source failed verification: {curated.identifier}"
            )
        abstract = " ".join(str(paper.get("abstract") or "").split())
        if not abstract:
            raise ValueError(f"curated arXiv source lacks abstract: {curated.identifier}")
        excerpt = _bounded_sentence_excerpt(abstract)
        source_id = f"arxiv:{curated.identifier}"
        sources.append(
            SourceRecord(
                source_id=source_id,
                source_type="arxiv",
                title=paper["title"],
                url=paper["url"],
                identifier=paper["arxiv_id"],
                authors=paper.get("authors", []),
                year=paper.get("year"),
                verified=True,
                metadata={
                    "evidence_pack_id": pack_id,
                    "evidence_pack_version": manifest.version,
                    "provenance": "official-arxiv-api",
                    "pdf_url": f"https://arxiv.org/pdf/{curated.identifier}",
                    "pdf_sha256": curated.pdf_sha256,
                    "relevance_score": 1.0,
                    "abstract_sha256": hashlib.sha256(
                        abstract.encode("utf-8")
                    ).hexdigest(),
                },
            )
        )
        facts.append(
            EvidenceFact(
                fact_id=_stable_id(source_id, abstract),
                claim=excerpt,
                quote=excerpt,
                source_id=source_id,
                section="abstract",
                page=curated.evidence_page,
                confidence=1.0,
                extraction_method="official-arxiv-abstract",
            )
        )

    for requested in manifest.datasets:
        resolved = await dataset_resolver(
            requested.name,
            role="source",
            client=client,
        )
        if not resolved.verified or not resolved.version or not resolved.license:
            raise ValueError(
                f"curated dataset failed verification: {requested.name}"
            )
        sources.append(
            SourceRecord(
                source_id=f"dataset:{resolved.name}",
                source_type="dataset",
                title=resolved.name,
                url=resolved.url,
                identifier=resolved.version,
                verified=True,
                metadata={
                    "evidence_pack_id": pack_id,
                    "evidence_pack_version": manifest.version,
                    "provenance": "official-huggingface-api",
                    "relevance_score": 1.0,
                    "dataset_spec": resolved.model_dump(mode="json"),
                },
            )
        )

    return EvidenceGraph(sources=sources, facts=facts)


def _stable_id(source_id: str, quote: str) -> str:
    digest = hashlib.sha256(f"{source_id}\0{quote}".encode()).hexdigest()[:16]
    return f"fact:{digest}"


async def _verify_pdf_checksums(
    sources: list[CuratedArxivSource],
    client: httpx.AsyncClient,
) -> None:
    responses = await asyncio.gather(
        *(
            client.get(f"https://arxiv.org/pdf/{source.identifier}")
            for source in sources
        )
    )
    for source, response in zip(sources, responses, strict=True):
        response.raise_for_status()
        content_type = response.headers.get("content-type", "").casefold()
        if "application/pdf" not in content_type:
            raise ValueError(f"official PDF response is invalid: {source.identifier}")
        digest = hashlib.sha256(response.content).hexdigest()
        if digest != source.pdf_sha256:
            raise ValueError(f"official PDF checksum changed: {source.identifier}")


def _normalize(value: str) -> str:
    return " ".join(value.casefold().split())


def _bounded_sentence_excerpt(text: str, max_chars: int = 650) -> str:
    sentences = [
        sentence.strip()
        for sentence in re.split(r"(?<=[.!?])\s+", text)
        if sentence.strip()
    ]
    selected: list[str] = []
    length = 0
    for sentence in sentences:
        added = len(sentence) + (1 if selected else 0)
        if selected and length + added > max_chars:
            break
        if not selected and len(sentence) > max_chars:
            raise ValueError("curated abstract begins with an overlong sentence")
        selected.append(sentence)
        length += added
    if not selected:
        raise ValueError("curated abstract has no complete sentence")
    return " ".join(selected)
