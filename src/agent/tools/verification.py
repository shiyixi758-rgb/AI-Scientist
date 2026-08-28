"""Thin LangChain wrappers around directly testable verification services."""

from __future__ import annotations

from typing import Any, Literal

from langchain_core.tools import tool
from pydantic import BaseModel, Field

from agent.services.datasets import resolve_dataset
from agent.services.references import resolve_reference
from agent.services.scientific_checks import run_scientific_check


class ResolveReferenceInput(BaseModel):
    model_config = {"extra": "forbid"}

    identifier_or_title: str = Field(min_length=1)


class ResolveDatasetInput(BaseModel):
    model_config = {"extra": "forbid"}

    name: str = Field(min_length=1)
    role: Literal["source", "target"] = "source"


class ScientificCheckInput(BaseModel):
    model_config = {"extra": "forbid"}

    request: dict[str, Any]


@tool("resolve_reference", args_schema=ResolveReferenceInput)
async def resolve_reference_tool(identifier_or_title: str) -> dict[str, Any]:
    """Resolve an arXiv identifier or title into normalized reference metadata."""
    result = await resolve_reference(identifier_or_title)
    return result.model_dump(mode="json")


@tool("resolve_dataset", args_schema=ResolveDatasetInput)
async def resolve_dataset_tool(
    name: str, role: Literal["source", "target"] = "source"
) -> dict[str, Any]:
    """Resolve requested Hugging Face dataset metadata through its official API."""
    result = await resolve_dataset(name, role=role)
    return result.model_dump(mode="json")


@tool("run_scientific_check", args_schema=ScientificCheckInput)
def run_scientific_check_tool(request: dict[str, Any]) -> dict[str, Any]:
    """Run one typed calculation from the scientific-check whitelist."""
    return run_scientific_check(request).model_dump(mode="json")
