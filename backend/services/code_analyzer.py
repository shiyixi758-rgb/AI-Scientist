"""Python code analyzer using the AST module.

Extracts functions, classes, TODOs, and docstrings from .py files.
Supports walking a whole repository directory.
"""

from __future__ import annotations

import ast
import os
from pathlib import Path
from typing import Any


def analyze_python_file(file_path: str | Path) -> dict[str, Any]:
    """Parse a single Python file and extract its structural elements."""
    file_path = Path(file_path)
    try:
        source = file_path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return {"file_path": str(file_path), "error": "unreadable", "functions": [], "classes": [], "todos": []}

    functions: list[dict[str, Any]] = []
    classes: list[dict[str, Any]] = []
    todos: list[dict[str, Any]] = []

    try:
        tree = ast.parse(source, filename=str(file_path))
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                docstring = ast.get_docstring(node) or ""
                # Collect decorator names
                decorators = [
                    ast.unparse(d) if hasattr(ast, "unparse") else ""
                    for d in node.decorator_list
                ]
                lines = source.split("\n")
                end_line = getattr(node, "end_lineno", node.lineno + 10)
                body_snippet = "\n".join(lines[node.lineno : min(end_line, node.lineno + 20)])
                functions.append(
                    {
                        "name": node.name,
                        "docstring": docstring[:500],
                        "line_start": node.lineno,
                        "line_end": end_line,
                        "decorators": decorators,
                        "body_snippet": body_snippet[:800],
                    }
                )
            elif isinstance(node, ast.ClassDef):
                docstring = ast.get_docstring(node) or ""
                classes.append(
                    {
                        "name": node.name,
                        "docstring": docstring[:300],
                        "line_start": node.lineno,
                    }
                )
    except SyntaxError as exc:
        return {
            "file_path": str(file_path),
            "error": f"SyntaxError: {exc}",
            "functions": [],
            "classes": [],
            "todos": [],
        }

    # Extract inline TODO / FIXME / HACK / NOTE comments
    for i, line in enumerate(source.split("\n"), start=1):
        stripped = line.strip()
        if any(tag in stripped for tag in ("TODO", "FIXME", "HACK", "NOTE", "XXX")):
            todos.append({"line": i, "text": stripped[:200]})

    return {
        "file_path": str(file_path),
        "language": "python",
        "functions": functions,
        "classes": classes,
        "todos": todos,
        "loc": len(source.split("\n")),
    }


def analyze_repo(repo_path: str | Path, max_files: int = 200) -> list[dict[str, Any]]:
    """Walk a repository directory and analyze all Python files.

    Returns a flat list of file analysis dicts sorted by number of functions.
    """
    repo_path = Path(repo_path)
    results: list[dict[str, Any]] = []

    skip_dirs = {
        ".git", "__pycache__", ".venv", "venv", "env",
        "node_modules", ".mypy_cache", "dist", "build",
    }

    py_files = []
    for root, dirs, files in os.walk(repo_path):
        dirs[:] = [d for d in dirs if d not in skip_dirs]
        for fname in files:
            if fname.endswith(".py"):
                py_files.append(Path(root) / fname)

    for fp in py_files[:max_files]:
        results.append(analyze_python_file(fp))

    results.sort(key=lambda r: len(r.get("functions", [])), reverse=True)
    return results


def extract_searchable_chunks(analysis: dict[str, Any]) -> list[dict[str, Any]]:
    """Convert a file analysis dict into a list of embeddable chunks.

    Each chunk is one function, with metadata for ChromaDB.
    """
    chunks = []
    file_path = analysis["file_path"]
    for fn in analysis.get("functions", []):
        text = (
            f"File: {file_path}\n"
            f"Function: {fn['name']}\n"
            f"Docstring: {fn['docstring']}\n"
            f"Code:\n{fn['body_snippet']}"
        )
        chunks.append(
            {
                "text": text,
                "metadata": {
                    "file_path": file_path,
                    "function_name": fn["name"],
                    "line_start": fn["line_start"],
                    "line_end": fn["line_end"],
                    "todos": "; ".join(t["text"] for t in analysis.get("todos", [])),
                },
            }
        )
    # If no functions, treat the whole file as one chunk
    if not chunks:
        todos_text = "; ".join(t["text"] for t in analysis.get("todos", []))
        chunks.append(
            {
                "text": f"File: {file_path}\nTODOs: {todos_text}",
                "metadata": {
                    "file_path": file_path,
                    "function_name": "__module__",
                    "line_start": 1,
                    "line_end": analysis.get("loc", 1),
                    "todos": todos_text,
                },
            }
        )
    return chunks
