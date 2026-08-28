"""ChromaDB wrapper for papers and code collections.

Collections:
  papers — one document per paper section (title, abstract, each section).
           metadata: paper_id, section, title, year, file_path
  code   — one document per Python function.
           metadata: file_path, function_name, line_start, line_end, todos
"""

from __future__ import annotations

from typing import Any

import chromadb

from agent.config import chroma_dir


def _get_client() -> chromadb.PersistentClient:
    data_dir = chroma_dir()
    data_dir.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(data_dir))


def get_papers_collection() -> chromadb.Collection:
    return _get_client().get_or_create_collection(
        "papers",
        metadata={"hnsw:space": "cosine"},
    )


def get_code_collection() -> chromadb.Collection:
    return _get_client().get_or_create_collection(
        "code",
        metadata={"hnsw:space": "cosine"},
    )


def upsert_paper(
    paper_id: str,
    title: str,
    sections: list[dict[str, Any]],
    embeddings: list[list[float]],
    year: str = "",
    file_path: str = "",
) -> None:
    """Upsert all sections of a paper into the papers collection."""
    col = get_papers_collection()
    existing = col.get(where={"paper_id": paper_id}, include=[])
    if existing["ids"]:
        col.delete(ids=existing["ids"])
    ids, docs, metas, embs = [], [], [], []
    for idx, (section, emb) in enumerate(zip(sections, embeddings)):
        chunk_id = f"{paper_id}__sec{idx}"
        ids.append(chunk_id)
        docs.append(section["content"][:2000])
        metadata: dict[str, Any] = {
            "paper_id": paper_id,
            "section": section["title"],
            "title": title,
            "year": year,
            "file_path": file_path,
        }
        if isinstance(section.get("page"), int):
            metadata["page"] = section["page"]
        metas.append(metadata)
        embs.append(emb)
    col.upsert(ids=ids, documents=docs, metadatas=metas, embeddings=embs)


def upsert_code_chunks(
    chunks: list[dict[str, Any]],
    embeddings: list[list[float]],
) -> None:
    """Upsert code function chunks into the code collection."""
    col = get_code_collection()
    ids, docs, metas, embs = [], [], [], []
    for chunk, emb in zip(chunks, embeddings):
        meta = chunk["metadata"]
        chunk_id = f"{meta['file_path']}::{meta['function_name']}".replace("/", "_").replace("\\", "_")
        ids.append(chunk_id[:512])
        docs.append(chunk["text"][:2000])
        metas.append(
            {
                "file_path": meta["file_path"],
                "function_name": meta["function_name"],
                "line_start": str(meta["line_start"]),
                "line_end": str(meta["line_end"]),
                "todos": meta.get("todos", ""),
            }
        )
        embs.append(emb)
    col.upsert(ids=ids, documents=docs, metadatas=metas, embeddings=embs)


def search_collection(
    collection_name: str,
    query_embedding: list[float],
    n_results: int = 5,
) -> list[dict[str, Any]]:
    """Search a collection by embedding vector.

    Returns a list of {content, metadata, distance} dicts.
    """
    if collection_name == "papers":
        col = get_papers_collection()
    elif collection_name == "code":
        col = get_code_collection()
    else:
        raise ValueError(f"Unknown collection: {collection_name}")

    results = col.query(
        query_embeddings=[query_embedding],
        n_results=min(n_results, col.count() or 1),
        include=["documents", "metadatas", "distances"],
    )
    output = []
    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        output.append({"content": doc, "metadata": meta, "distance": dist})
    return output


def list_papers() -> list[dict[str, Any]]:
    """Return distinct papers stored (deduped by paper_id)."""
    col = get_papers_collection()
    if col.count() == 0:
        return []
    all_items = col.get(include=["metadatas"])
    seen: dict[str, dict] = {}
    for meta in all_items["metadatas"]:
        pid = meta["paper_id"]
        if pid not in seen:
            seen[pid] = meta
    return list(seen.values())


def delete_paper(paper_id: str) -> int:
    """Delete all chunks belonging to a paper. Returns deleted count."""
    col = get_papers_collection()
    results = col.get(where={"paper_id": paper_id}, include=[])
    ids_to_delete = results["ids"]
    if ids_to_delete:
        col.delete(ids=ids_to_delete)
    return len(ids_to_delete)
