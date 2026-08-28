from pathlib import Path

import fitz
import pytest

from agent import config, prompts
from agent.graph_schema import normalize_graph
from agent.llm import QwenSettings, create_qwen_llm
from backend.services import embedder
from backend.services.pdf_parser import parse_pdf
from scripts.migrate_data import migrate


def test_relative_paths_are_repo_rooted_from_any_cwd(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("WORKSPACE_DIR", "data-test")
    monkeypatch.setenv("CHROMA_DIR", "vectors-test")

    expected_workspace = (config.REPO_ROOT / "data-test").resolve()
    expected_chroma = (config.REPO_ROOT / "vectors-test").resolve()
    for cwd in (config.REPO_ROOT, config.REPO_ROOT / "backend", tmp_path):
        monkeypatch.chdir(cwd)
        assert config.workspace_dir() == expected_workspace
        assert config.chroma_dir() == expected_chroma


def test_required_prompt_files_load_and_missing_files_fail(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    assert "AgentForPaper" in prompts.load_soul()
    assert prompts.load_skill("paper_search").strip()

    monkeypatch.setattr(prompts, "REPO_ROOT", tmp_path)
    with pytest.raises(FileNotFoundError, match="Required SOUL"):
        prompts.load_soul()
    with pytest.raises(FileNotFoundError, match="skill 'missing'"):
        prompts.load_skill("missing")


def test_graph_normalization_round_trip_preserves_schema() -> None:
    legacy = {
        "nodes": [
            {
                "id": "paper-1",
                "title": "Paper",
                "abstract": "A",
                "position": {"x": 10, "y": 20},
            },
            {
                "id": "code-1",
                "type": "code",
                "data": {"label": "Code", "path": "src/a.py"},
            },
        ],
        "links": [
            {"source": "code-1", "target": "paper-1", "type": "implements"},
        ],
    }

    canonical = normalize_graph(legacy)
    assert canonical["nodes"][0] == {
        "id": "paper-1",
        "type": "paper",
        "data": {"title": "Paper", "abstract": "A", "label": "Paper"},
        "position": {"x": 10, "y": 20},
    }
    assert canonical["nodes"][1]["type"] == "code"
    assert canonical["nodes"][1]["data"]["path"] == "src/a.py"
    assert canonical["edges"] == [
        {"source": "code-1", "target": "paper-1", "label": "implements"},
    ]
    assert normalize_graph(canonical) == canonical


def test_graph_normalization_recovers_legacy_code_node_type() -> None:
    legacy = {
        "nodes": [
            {
                "id": "repo-1",
                "type": "paper",
                "data": {
                    "label": "legacy_repo",
                    "path": r"D:\legacy_repo",
                    "python_files": 12,
                },
            }
        ],
        "edges": [],
    }

    canonical = normalize_graph(legacy)
    assert canonical["nodes"][0]["type"] == "code"


def test_pdf_parser_emits_page_aware_sentence_chunks(tmp_path: Path) -> None:
    pdf_path = tmp_path / "traceable.pdf"
    document = fitz.open()
    first = document.new_page()
    first.insert_text(
        (72, 72),
        "Traceable Research\nAbstract\nFirst complete finding. Second complete finding.\n"
        "1 Introduction\nPage one evidence.",
    )
    second = document.new_page()
    second.insert_text((72, 72), "Page two finding. Additional explanation.")
    document.save(pdf_path)
    document.close()

    parsed = parse_pdf(pdf_path)
    chunks = parsed["page_chunks"]
    assert {chunk["page"] for chunk in chunks} == {1, 2}
    assert all(chunk["content"].endswith((".", "!", "?")) for chunk in chunks)
    assert all(len(chunk["content"]) <= 800 for chunk in chunks)


@pytest.mark.anyio
async def test_dashscope_embeddings_never_exceed_batch_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[list[str]] = []

    class FakeResponse:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            batch = calls[-1]
            return {
                "data": [
                    {"index": index, "embedding": [float(index)]}
                    for index in range(len(batch))
                ]
            }

    class FakeClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

        async def post(self, _url, *, headers, json):
            calls.append(json["input"])
            return FakeResponse()

    monkeypatch.setenv("DASHSCOPE_API_KEY", "test-key")
    monkeypatch.setattr(
        embedder.httpx,
        "AsyncClient",
        lambda **_kwargs: FakeClient(),
    )

    embeddings = await embedder.aembed_texts([str(index) for index in range(21)])
    assert [len(batch) for batch in calls] == [10, 10, 1]
    assert len(embeddings) == 21


def test_migration_is_idempotent_and_never_overwrites(tmp_path: Path) -> None:
    source = tmp_path / "legacy"
    destination = tmp_path / "data"
    source.mkdir()
    destination.mkdir()
    (source / "new.txt").write_text("new", encoding="utf-8")
    (source / "conflict.txt").write_text("legacy", encoding="utf-8")
    (destination / "conflict.txt").write_text("canonical", encoding="utf-8")

    dry_run = migrate([source], destination)
    assert len(dry_run["copy"]) == 1
    assert len(dry_run["conflicts"]) == 1
    assert not (destination / "new.txt").exists()

    applied = migrate([source], destination, apply=True)
    assert Path(applied["backup"]).is_dir()
    assert (destination / "new.txt").read_text(encoding="utf-8") == "new"
    assert (destination / "conflict.txt").read_text(encoding="utf-8") == "canonical"

    repeated = migrate([source], destination, apply=True)
    assert repeated["copy"] == []
    assert repeated["backup"] is None
    assert len(repeated["same"]) == 1
    assert len(repeated["conflicts"]) == 1


def test_qwen_settings_and_model_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TEST_QWEN_KEY", "test-only")
    settings = QwenSettings(
        provider="test-provider",
        model="qwen-test",
        base_url="https://example.invalid/v1",
        api_key_env="TEST_QWEN_KEY",
        timeout_seconds=12,
        max_retries=1,
    )

    metadata = settings.metadata(
        temperature=0.1,
        prompt_version="prompt-v2",
        schema_version="schema-v3",
    )
    assert metadata["model"] == "qwen-test"
    assert metadata["prompt_version"] == "prompt-v2"
    assert "api_key_env" not in metadata

    bound = create_qwen_llm(
        temperature=0.1,
        prompt_version="prompt-v2",
        schema_version="schema-v3",
        settings=settings,
    )
    assert bound.config["metadata"] == metadata


def test_qwen_model_requires_configured_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("MISSING_QWEN_KEY", raising=False)
    settings = QwenSettings(
        provider="test",
        model="qwen-test",
        base_url="https://example.invalid/v1",
        api_key_env="MISSING_QWEN_KEY",
        timeout_seconds=1,
        max_retries=0,
    )
    with pytest.raises(EnvironmentError, match="MISSING_QWEN_KEY"):
        create_qwen_llm(settings=settings)
