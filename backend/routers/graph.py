"""Knowledge graph CRUD router.

Wraps the NetworkX JSON files already produced by the LangGraph graph_expert tool.
Provides REST endpoints the frontend uses to load and update the graph.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

router = APIRouter(prefix="/graph", tags=["graph"])

_GRAPH_DIR = Path(os.environ.get("WORKSPACE_DIR", "./data"))


class EdgeUpdate(BaseModel):
    source: str
    target: str
    label: str = "relates-to"


class NodeUpdate(BaseModel):
    id: str
    label: str
    type: str = "paper"
    metadata: dict = {}


# ── helpers ────────────────────────────────────────────────────────────────────

def _graph_path(name: str) -> Path:
    _GRAPH_DIR.mkdir(parents=True, exist_ok=True)
    return _GRAPH_DIR / f"{name}.json"


def _load(name: str) -> dict:
    p = _graph_path(name)
    if not p.exists():
        return {"nodes": [], "edges": []}
    return json.loads(p.read_text(encoding="utf-8"))


def _save(name: str, data: dict) -> None:
    _graph_path(name).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


# ── endpoints ──────────────────────────────────────────────────────────────────

@router.get("/list")
def list_graphs():
    """List all saved knowledge graphs."""
    _GRAPH_DIR.mkdir(parents=True, exist_ok=True)
    graphs = [p.stem for p in _GRAPH_DIR.glob("*.json") if not p.stem.startswith("_")]
    return {"graphs": graphs}


@router.get("/{name}")
def get_graph(name: str):
    """Load a knowledge graph by name."""
    return _load(name)


@router.post("/{name}/node")
def add_node(name: str, node: NodeUpdate):
    """Add or update a node in a knowledge graph."""
    data = _load(name)
    existing_ids = {n["id"] for n in data["nodes"]}
    if node.id not in existing_ids:
        data["nodes"].append({
            "id": node.id,
            "label": node.label,
            "type": node.type,
            **node.metadata,
        })
        _save(name, data)
    return data


@router.post("/{name}/edge")
def add_edge(name: str, edge: EdgeUpdate):
    """Add an edge between two nodes."""
    data = _load(name)
    new_edge = {"source": edge.source, "target": edge.target, "label": edge.label}
    if new_edge not in data["edges"]:
        data["edges"].append(new_edge)
        _save(name, data)
    return data


@router.delete("/{name}/node/{node_id}")
def delete_node(name: str, node_id: str):
    """Remove a node and all its edges from the graph."""
    data = _load(name)
    data["nodes"] = [n for n in data["nodes"] if n["id"] != node_id]
    data["edges"] = [
        e for e in data["edges"]
        if e["source"] != node_id and e["target"] != node_id
    ]
    _save(name, data)
    return data


@router.put("/{name}")
def replace_graph(name: str, body: dict):
    """Fully replace a graph (used by frontend drag saves)."""
    _save(name, body)
    return {"status": "saved"}
