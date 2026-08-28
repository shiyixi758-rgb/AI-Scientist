"""Hugging Face dataset metadata resolution."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Literal
from urllib.parse import quote

import httpx

from agent.schemas import DatasetSpec, EvidenceGraph

_HF_API = "https://huggingface.co/api/datasets"
_HF_INFO_API = "https://datasets-server.huggingface.co/info"


async def resolve_dataset(
    name: str,
    *,
    role: Literal["source", "target"] = "source",
    client: httpx.AsyncClient | None = None,
) -> DatasetSpec:
    """Look up official Hugging Face API metadata for one requested dataset."""
    dataset_name = name.strip()
    if client is None:
        async with httpx.AsyncClient(timeout=20) as owned_client:
            return await _resolve_dataset_with_client(
                dataset_name,
                role,
                owned_client,
            )
    return await _resolve_dataset_with_client(dataset_name, role, client)


async def _resolve_dataset_with_client(
    dataset_name: str,
    role: Literal["source", "target"],
    client: httpx.AsyncClient,
) -> DatasetSpec:
    response = await client.get(
        f"{_HF_API}/{quote(dataset_name, safe='/')}"
    )
    if response.status_code in {401, 403, 404}:
        return _unverified(dataset_name, role)
    response.raise_for_status()
    payload = response.json()
    card_data = payload.get("cardData") or {}
    raw_license = card_data.get("license")
    if isinstance(raw_license, list):
        license_name = ", ".join(
            str(item).strip() for item in raw_license if str(item).strip()
        ) or None
    elif raw_license is None:
        license_name = None
    else:
        license_name = str(raw_license)

    info_response = await client.get(
        _HF_INFO_API,
        params={"dataset": payload.get("id") or dataset_name},
    )
    if not info_response.is_success:
        error = info_response.text.casefold()
        if (
            info_response.status_code in {400, 401, 403, 404}
            or "no (supported) data files" in error
        ):
            return DatasetSpec(
                name=payload.get("id") or dataset_name,
                role=role,
                url=f"https://huggingface.co/datasets/{payload.get('id') or dataset_name}",
                version=payload.get("sha"),
                license=license_name,
                verified=False,
            )
        info_response.raise_for_status()

    dataset_info = info_response.json().get("dataset_info") or {}
    if not dataset_info:
        return _unverified(dataset_name, role)
    features = sorted(
        {
            feature
            for config in dataset_info.values()
            for feature in (config.get("features") or {})
        }
    )
    labels = sorted(
        {
            str(label)
            for config in dataset_info.values()
            for feature in (config.get("features") or {}).values()
            if isinstance(feature, dict)
            and feature.get("_type") == "ClassLabel"
            for label in feature.get("names", [])
        }
    )
    config_sizes = [
        sum(
            int(split.get("num_examples") or 0)
            for split in (config.get("splits") or {}).values()
        )
        for config in dataset_info.values()
    ]
    sample_size = max(config_sizes, default=0) or None
    return DatasetSpec(
        name=payload.get("id") or dataset_name,
        role=role,
        url=f"https://huggingface.co/datasets/{payload.get('id') or dataset_name}",
        version=payload.get("sha"),
        license=license_name,
        features=features,
        labels=labels,
        sample_size=sample_size,
        verified=bool(payload.get("id") and features and sample_size),
    )


def _unverified(
    dataset_name: str,
    role: Literal["source", "target"],
) -> DatasetSpec:
    return DatasetSpec(
        name=dataset_name,
        role=role,
        url=f"https://huggingface.co/datasets/{dataset_name}",
        verified=False,
    )


async def ground_dataset_specs(
    datasets: list[DatasetSpec],
    evidence: EvidenceGraph,
    *,
    resolver: Callable[..., Awaitable[DatasetSpec]] = resolve_dataset,
) -> list[DatasetSpec]:
    """Replace model verification claims with provider-resolved metadata."""
    catalog: dict[str, DatasetSpec] = {}
    for source in evidence.sources:
        raw_spec = source.metadata.get("dataset_spec")
        if source.source_type == "dataset" and isinstance(raw_spec, dict):
            spec = DatasetSpec.model_validate(raw_spec)
            if spec.verified:
                catalog[spec.name.casefold()] = spec

    grounded: list[DatasetSpec] = []
    for dataset in datasets:
        if dataset.role == "target":
            grounded.append(dataset.model_copy(update={"verified": False}))
            continue

        curated = catalog.get(dataset.name.casefold())
        if curated is not None:
            grounded.append(curated)
            continue

        if "/" in dataset.name:
            resolved = await resolver(dataset.name, role="source")
            grounded.append(resolved)
            continue

        grounded.append(dataset.model_copy(update={"verified": False}))
    return grounded
