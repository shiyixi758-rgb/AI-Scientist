"""Knowledge graph CRUD router.

Wraps the NetworkX JSON files already produced by the LangGraph graph_expert tool.
Provides REST endpoints the frontend uses to load and update the graph.
"""

from __future__ import annotations

import json
from pathlib import Path

from fastapi import APIRouter
from pydantic import BaseModel, Field

from agent.config import workspace_dir
from agent.graph_schema import normalize_graph, normalize_node

router = APIRouter(prefix="/graph", tags=["graph"])


class EdgeUpdate(BaseModel):
    id: str | None = None
    source: str
    target: str
    label: str = "relates-to"


class NodeUpdate(BaseModel):
    id: str
    type: str = "paper"
    data: dict = Field(default_factory=dict)
    position: dict | None = None
    label: str | None = None
    metadata: dict = Field(default_factory=dict)


# ── helpers ────────────────────────────────────────────────────────────────────

def _graph_path(name: str) -> Path:
    graph_dir = workspace_dir()
    graph_dir.mkdir(parents=True, exist_ok=True)
    return graph_dir / f"{name}.json"


def _load(name: str) -> dict:
    p = _graph_path(name)
    if not p.exists():
        return {"nodes": [], "edges": []}
    return normalize_graph(json.loads(p.read_text(encoding="utf-8")))


def _save(name: str, data: dict) -> None:
    canonical = normalize_graph(data)
    _graph_path(name).write_text(
        json.dumps(canonical, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _delete_paper_chunks(nodes: list[dict]) -> None:
    if not nodes:
        return
    from services.chroma_store import delete_paper

    for node in nodes:
        if node["type"] == "paper":
            delete_paper(node["id"])


# ── endpoints ──────────────────────────────────────────────────────────────────

@router.get("/list")
def list_graphs():
    """List all saved knowledge graphs."""
    graph_dir = workspace_dir()
    graph_dir.mkdir(parents=True, exist_ok=True)
    graphs = [p.stem for p in graph_dir.glob("*.json") if not p.stem.startswith("_")]
    return {"graphs": graphs}


@router.get("/{name}")
def get_graph(name: str):
    """Load a knowledge graph by name."""
    return _load(name)


@router.post("/{name}/node")
def add_node(name: str, node: NodeUpdate):
    """Add or update a node in a knowledge graph."""
    data = _load(name)
    node_data = {**node.metadata, **node.data}
    if node.label:
        node_data.setdefault("label", node.label)
    canonical = normalize_node({
        "id": node.id,
        "type": node.type,
        "data": node_data,
        "position": node.position,
    })
    data["nodes"] = [n for n in data["nodes"] if n["id"] != node.id]
    data["nodes"].append(canonical)
    _save(name, data)
    return data


@router.post("/{name}/edge")
def add_edge(name: str, edge: EdgeUpdate):
    """Add an edge between two nodes."""
    data = _load(name)
    new_edge = {
        "source": edge.source,
        "target": edge.target,
        "label": edge.label,
    }
    if edge.id:
        new_edge["id"] = edge.id
    if new_edge not in data["edges"]:
        data["edges"].append(new_edge)
        _save(name, data)
    return data


@router.delete("/{name}/node/{node_id}")
def delete_node(name: str, node_id: str):
    """Remove a node and all its edges from the graph."""
    data = _load(name)
    removed = next((n for n in data["nodes"] if n["id"] == node_id), None)
    data["nodes"] = [n for n in data["nodes"] if n["id"] != node_id]
    data["edges"] = [
        e for e in data["edges"]
        if e["source"] != node_id and e["target"] != node_id
    ]
    _save(name, data)
    _delete_paper_chunks([removed] if removed else [])
    return data


@router.put("/{name}")
def replace_graph(name: str, body: dict):
    """Fully replace a graph (used by frontend drag saves)."""
    previous = _load(name)
    canonical = normalize_graph(body)
    _save(name, canonical)
    remaining_ids = {node["id"] for node in canonical["nodes"]}
    removed = [node for node in previous["nodes"] if node["id"] not in remaining_ids]
    _delete_paper_chunks(removed)
    return canonical
