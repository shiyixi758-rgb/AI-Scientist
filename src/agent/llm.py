"""Single, auditable Qwen model construction point."""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from typing import Any

from langchain_openai import ChatOpenAI

_DEFAULT_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"


@dataclass(frozen=True)
class QwenSettings:
    """Immutable settings recorded with every model call."""

    provider: str
    model: str
    base_url: str
    api_key_env: str
    timeout_seconds: float
    max_retries: int

    @classmethod
    def from_env(cls) -> "QwenSettings":
        """Load the deliberately small OpenAI-compatible Qwen configuration."""
        return cls(
            provider=os.getenv("QWEN_PROVIDER", "dashscope"),
            model=os.getenv("QWEN_MODEL", "qwen-plus"),
            base_url=os.getenv("QWEN_BASE_URL", _DEFAULT_BASE_URL),
            api_key_env=os.getenv("QWEN_API_KEY_ENV", "DASHSCOPE_API_KEY"),
            timeout_seconds=float(os.getenv("QWEN_TIMEOUT_SECONDS", "180")),
            max_retries=int(os.getenv("QWEN_MAX_RETRIES", "1")),
        )

    def metadata(
        self,
        *,
        temperature: float,
        prompt_version: str,
        schema_version: str,
    ) -> dict[str, Any]:
        """Return non-secret run metadata for tracing and reproducibility."""
        data = asdict(self)
        data.pop("api_key_env")
        return {
            **data,
            "temperature": temperature,
            "prompt_version": prompt_version,
            "schema_version": schema_version,
        }


def create_qwen_llm(
    *,
    temperature: float = 0.2,
    prompt_version: str = "legacy-v1",
    schema_version: str = "messages-v1",
    settings: QwenSettings | None = None,
):
    """Create a Qwen chat model with stable tracing metadata."""
    config = settings or QwenSettings.from_env()
    api_key = os.getenv(config.api_key_env, "")
    if not api_key or api_key == "your-dashscope-api-key-here":
        raise EnvironmentError(
            f"{config.api_key_env} is not set. Add it to your .env file."
        )

    model = ChatOpenAI(
        model=config.model,
        api_key=api_key,
        base_url=config.base_url,
        temperature=temperature,
        timeout=config.timeout_seconds,
        max_retries=config.max_retries,
    )
    return model.with_config(
        tags=["qwen", config.provider, config.model],
        metadata=config.metadata(
            temperature=temperature,
            prompt_version=prompt_version,
            schema_version=schema_version,
        ),
    )
