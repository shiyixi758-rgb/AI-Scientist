"""Embedding service using DashScope text-embedding-v3.

Uses the OpenAI-compatible endpoint so no extra SDK is needed.
"""

from __future__ import annotations

import os
from typing import Union

import httpx

_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
_MODEL = "text-embedding-v3"
_BATCH_SIZE = 10  # text-embedding-v3 rejects batches larger than 10


def _get_api_key() -> str:
    key = os.environ.get("DASHSCOPE_API_KEY", "")
    if not key:
        raise EnvironmentError("DASHSCOPE_API_KEY is not set")
    return key


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Embed a list of texts synchronously, batching automatically."""
    api_key = _get_api_key()
    all_embeddings: list[list[float]] = []

    for i in range(0, len(texts), _BATCH_SIZE):
        batch = texts[i : i + _BATCH_SIZE]
        with httpx.Client(timeout=60) as client:
            resp = client.post(
                f"{_BASE_URL}/embeddings",
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                json={"model": _MODEL, "input": batch},
            )
            resp.raise_for_status()
            data = resp.json()
        # Sort by index to guarantee order
        items = sorted(data["data"], key=lambda x: x["index"])
        all_embeddings.extend(item["embedding"] for item in items)

    return all_embeddings


def embed_text(text: str) -> list[float]:
    """Embed a single text string."""
    return embed_texts([text])[0]


async def aembed_text(text: str) -> list[float]:
    """Async variant for use inside FastAPI path operations."""
    api_key = _get_api_key()
    async with httpx.AsyncClient(timeout=60) as client:
        resp = await client.post(
            f"{_BASE_URL}/embeddings",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json={"model": _MODEL, "input": [text]},
        )
        resp.raise_for_status()
        return resp.json()["data"][0]["embedding"]


async def aembed_texts(texts: list[str]) -> list[list[float]]:
    """Async batch embedding."""
    api_key = _get_api_key()
    all_embeddings: list[list[float]] = []

    async with httpx.AsyncClient(timeout=60) as client:
        for i in range(0, len(texts), _BATCH_SIZE):
            batch = texts[i : i + _BATCH_SIZE]
            resp = await client.post(
                f"{_BASE_URL}/embeddings",
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                json={"model": _MODEL, "input": batch},
            )
            resp.raise_for_status()
            items = sorted(resp.json()["data"], key=lambda x: x["index"])
            all_embeddings.extend(item["embedding"] for item in items)

    return all_embeddings
