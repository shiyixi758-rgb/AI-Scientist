"""Canonical knowledge-graph JSON normalization."""

from __future__ import annotations

from typing import Any


def normalize_node(raw: dict[str, Any]) -> dict[str, Any]:
    """Normalize flat, nested, or NetworkX node data."""
    node_id = str(raw.get("id", ""))
    position = raw.get("position")

    if isinstance(raw.get("data"), dict):
        data = dict(raw["data"])
    else:
        data = {
            key: value
            for key, value in raw.items()
            if key not in {"id", "type", "position"}
        }
    data.setdefault("label", data.get("title") or node_id)
    looks_like_code = bool(data.get("path")) and (
        "python_files" in data or "file_path" not in data
    )
    node_type = (
        "code" if raw.get("type") == "code" or looks_like_code else "paper"
    )

    node: dict[str, Any] = {"id": node_id, "type": node_type, "data": data}
    if isinstance(position, dict) and "x" in position and "y" in position:
        node["position"] = {"x": position["x"], "y": position["y"]}
    return node


def normalize_edge(raw: dict[str, Any]) -> dict[str, Any]:
    """Normalize frontend and NetworkX edge fields."""
    edge = {
        "source": str(raw.get("source", "")),
        "target": str(raw.get("target", "")),
        "label": str(raw.get("label") or raw.get("type") or "relates-to"),
    }
    if raw.get("id") is not None:
        edge["id"] = str(raw["id"])
    return edge


def normalize_graph(raw: Any) -> dict[str, list[dict[str, Any]]]:
    """Return the canonical nodes/edges graph shape."""
    if not isinstance(raw, dict):
        return {"nodes": [], "edges": []}
    nodes = raw.get("nodes") if isinstance(raw.get("nodes"), list) else []
    raw_edges = raw.get("edges", raw.get("links", []))
    edges = raw_edges if isinstance(raw_edges, list) else []
    return {
        "nodes": [normalize_node(node) for node in nodes if isinstance(node, dict)],
        "edges": [normalize_edge(edge) for edge in edges if isinstance(edge, dict)],
    }
