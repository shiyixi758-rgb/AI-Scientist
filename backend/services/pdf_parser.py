"""PDF parser using PyMuPDF.

Extracts title, abstract, sections, and metadata from academic paper PDFs.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import fitz  # PyMuPDF


def _clean(text: str) -> str:
    """Normalise whitespace and remove hyphenation artifacts."""
    text = re.sub(r"-\n", "", text)
    text = re.sub(r"\n+", " ", text)
    return text.strip()


def _extract_title(doc: fitz.Document) -> str:
    """Best-effort title: first large-font line on page 0."""
    page = doc[0]
    blocks = page.get_text("dict")["blocks"]
    best_size = 0.0
    best_text = ""
    for block in blocks:
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            for span in line.get("spans", []):
                if span["size"] > best_size:
                    best_size = span["size"]
                    best_text = span["text"].strip()
    return best_text or doc.metadata.get("title", "Unknown Title")


def _extract_abstract(full_text: str) -> str:
    """Extract abstract between 'Abstract' header and 'Introduction'."""
    pattern = re.compile(
        r"(?i)\babstract\b[:\s]*(.+?)(?=\b(?:1\.?\s*introduction|keywords?)\b)",
        re.DOTALL,
    )
    m = pattern.search(full_text[:8000])
    if m:
        return _clean(m.group(1))[:2000]
    # Fallback: first 500 chars after first page header area
    return _clean(full_text[200:800])


def _extract_sections(full_text: str) -> list[dict[str, str]]:
    """Split document into named sections (best-effort heuristic)."""
    section_pattern = re.compile(
        r"(?m)^(\d+\.?\s+[A-Z][A-Za-z\s]{3,60})\n"
    )
    matches = list(section_pattern.finditer(full_text))
    if not matches:
        # No section headers found — return chunked paragraphs
        chunks = [full_text[i : i + 1500] for i in range(0, min(len(full_text), 12000), 1500)]
        return [{"title": f"chunk_{i}", "content": _clean(c)} for i, c in enumerate(chunks)]

    sections: list[dict[str, str]] = []
    for idx, match in enumerate(matches):
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(full_text)
        sections.append(
            {
                "title": match.group(1).strip(),
                "content": _clean(full_text[start:end])[:3000],
            }
        )
    return sections


def parse_pdf(pdf_path: str | Path) -> dict[str, Any]:
    """Parse an academic PDF and return structured content.

    Returns:
        {
          title, abstract, sections[{title, content}],
          full_text (first 15k chars), num_pages, metadata
        }
    """
    pdf_path = Path(pdf_path)
    doc = fitz.open(str(pdf_path))

    full_text = "\n".join(page.get_text() for page in doc)

    title = _extract_title(doc)
    abstract = _extract_abstract(full_text)
    sections = _extract_sections(full_text)

    return {
        "title": title,
        "abstract": abstract,
        "sections": sections,
        "full_text": full_text[:15000],
        "num_pages": len(doc),
        "metadata": {
            "author": doc.metadata.get("author", ""),
            "subject": doc.metadata.get("subject", ""),
            "keywords": doc.metadata.get("keywords", ""),
        },
    }
