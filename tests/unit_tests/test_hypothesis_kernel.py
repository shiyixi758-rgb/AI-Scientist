from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
from pydantic import ValidationError

from agent.artifact_validator import (
    merge_review_issues,
    normalize_model_review_issues,
    validate_artifacts,
)
from agent.evaluation import evaluate_artifacts
from agent.hypothesis_graph import (
    MAX_REVISIONS,
    StructuredKernelComponents,
    _merge_evidence,
    build_hypothesis_graph,
    controller_update,
    determine_rework_route,
)
from agent.retrieval import ArxivRetrievalAdapter, LocalRagRetrievalAdapter
from agent.schemas import (
    DatasetSpec,
    DerivationStep,
    EvidenceFact,
    EvidenceGraph,
    ExperimentPlan,
    ExperimentPlanBatch,
    HypothesisBatch,
    HypothesisCandidate,
    IssueCode,
    ReasoningType,
    ResearchBrief,
    ReviewBatch,
    ReviewIssue,
    SourceRecord,
)
from agent.services.datasets import resolve_dataset
from agent.services.references import resolve_reference
from agent.services.scientific_checks import run_scientific_check


def _evidence(
    fact_id: str = "f1", *, source_verified: bool = True
) -> EvidenceGraph:
    return EvidenceGraph(
        sources=[
            SourceRecord(
                source_id="s1",
                source_type="arxiv",
                title="Verified source",
                url="https://arxiv.org/abs/2401.00001",
                identifier="2401.00001",
                authors=["Researcher"],
                year=2024,
                verified=source_verified,
            )
        ],
        facts=[
            EvidenceFact(
                fact_id=fact_id,
                claim="A measurable pattern exists",
                quote="A measurable pattern exists in all trials.",
                source_id="s1",
                confidence=0.9,
            )
        ],
    )


def _candidate(identifier: str, fact_id: str = "f1") -> HypothesisCandidate:
    return HypothesisCandidate(
        hypothesis_id=identifier,
        title=f"Candidate {identifier}",
        statement="Intervention A changes outcome B",
        reasoning_type=ReasoningType.INDUCTIVE,
        supporting_fact_ids=[fact_id],
        derivation_steps=[
            DerivationStep(
                step_id=f"step-{identifier}",
                premise_ids=[fact_id],
                conclusion="Intervention A changes outcome B",
            )
        ],
        prediction="B increases under A",
        falsification_criteria=["B does not increase"],
        scope_conditions=["Fixed benchmark"],
        novelty_rationale="Tests a new transfer",
    )


def _plan(identifier: str, method: str = "initial") -> ExperimentPlan:
    return ExperimentPlan(
        hypothesis_id=identifier,
        technical_details=["Use a fixed split"],
        datasets=[DatasetSpec(name="test", role="target", verified=True)],
        methods=[method],
        baselines=["control"],
        metrics=["mean difference"],
        statistical_tests=["confidence interval"],
        scientific_checks=[
            {
                "check_type": "proportion_sample_size",
                "proportion": 0.5,
                "margin_error": 0.05,
                "confidence": 0.95,
            }
        ],
        resource_estimate="1 CPU hour",
        expected_results="A measurable difference",
    )


def _issue(
    code: IssueCode,
    artifact_id: str = "h-pattern",
) -> ReviewIssue:
    return ReviewIssue(
        issue_id=f"issue-{code.value}-{artifact_id}",
        code=code,
        severity="error",
        artifact_id=artifact_id,
        message="Required correction",
        required_action="Revise the targeted artifact",
    )


@pytest.mark.parametrize(
    ("code", "route"),
    [
        (IssueCode.INVALID_REFERENCE, "evidence_rework"),
        (IssueCode.DATA_UNAVAILABLE, "method_rework"),
        (IssueCode.NOT_FALSIFIABLE, "candidate_rework"),
        (IssueCode.UNSUPPORTED_CLAIM, "candidate_rework"),
        (IssueCode.METHOD_MISMATCH, "method_rework"),
        (IssueCode.INSUFFICIENT_BASELINE, "method_rework"),
        (IssueCode.OFF_TOPIC, "candidate_rework"),
        (IssueCode.MISSING_EVIDENCE_LOCATOR, "evidence_rework"),
    ],
)
def test_issue_codes_route_to_targeted_rework(
    code: IssueCode, route: str
) -> None:
    assert determine_rework_route([code]) == route


def test_controller_enforces_max_revision_and_hash_stall() -> None:
    state = {
        "evidence_graph": _evidence(),
        "candidates": [_candidate("h-pattern")],
        "experiment_plans": [_plan("h-pattern")],
        "review_issues": [_issue(IssueCode.METHOD_MISMATCH)],
        "iteration": MAX_REVISIONS,
    }
    exhausted = controller_update(state)
    assert exhausted["route"] == "halt_exhausted"
    assert exhausted["status"] == "halted"
    assert exhausted["iteration"] == MAX_REVISIONS

    state["iteration"] = 0
    first = controller_update(state)
    stalled = controller_update({**state, **first})
    assert first["route"] == "method_rework"
    assert stalled["route"] == "halt_stalled"
    assert "STALLED_ARTIFACT_HASH" in stalled["decisions"][-1].reason_codes


def test_controller_accepts_clean_candidate_and_rejects_failed_peer() -> None:
    failed = _candidate("h-failed")
    clean = _candidate("h-clean")
    issue = ReviewIssue(
        issue_id="failed-claim",
        code=IssueCode.UNSUPPORTED_CLAIM,
        severity="error",
        artifact_id="h-failed",
        message="The effect size is unsupported.",
        required_action="Remove the unsupported magnitude.",
    )
    update = controller_update(
        {
            "evidence_graph": _evidence(),
            "candidates": [failed, clean],
            "experiment_plans": [_plan("h-failed"), _plan("h-clean")],
            "review_issues": [issue],
            "iteration": 0,
        }
    )
    assert update["route"] == "accepted"
    assert update["status"] == "accepted"
    assert {
        candidate.hypothesis_id: candidate.status
        for candidate in update["candidates"]
    } == {"h-failed": "rejected", "h-clean": "accepted"}
    assert update["review_issues"][0].resolved is True
    assert "PARTIAL_ACCEPTANCE" in update["decisions"][-1].reason_codes


def test_graph_compiles_with_injected_components_without_qwen(tmp_path: Path) -> None:
    graph = build_hypothesis_graph(
        components=FakeComponents(), artifact_root=tmp_path
    )
    nodes = set(graph.get_graph().nodes)
    assert {
        "evidence_curator",
        "pattern_discovery",
        "mechanism_reasoning",
        "falsification_reviewer",
        "artifact_validator",
        "controller",
        "report_compiler",
    } <= nodes


class FakeComponents:
    def __init__(self) -> None:
        self.pattern_calls = 0
        self.mechanism_calls = 0
        self.method_calls = 0
        self.review_calls = 0

    async def curate_evidence(self, brief, issues=None):
        return _evidence()

    async def discover_patterns(self, evidence, brief):
        self.pattern_calls += 1
        assert evidence == _evidence()
        assert brief.question
        return HypothesisBatch(candidates=[_candidate("h-pattern")])

    async def reason_mechanisms(self, evidence, brief):
        self.mechanism_calls += 1
        assert evidence == _evidence()
        assert brief.question
        return HypothesisBatch(candidates=[_candidate("h-mechanism")])

    async def design_methods(self, evidence, candidates, issues=None):
        self.method_calls += 1
        method = "revised" if self.method_calls > 1 else "initial"
        return ExperimentPlanBatch(
            plans=[_plan(candidate.hypothesis_id, method) for candidate in candidates]
        )

    async def revise_candidates(self, evidence, candidates, issues, brief):
        raise AssertionError("candidate rework was not targeted")

    async def review(self, evidence, candidates, plans):
        self.review_calls += 1
        if self.review_calls == 1:
            return ReviewBatch(
                issues=[
                    _issue(IssueCode.METHOD_MISMATCH, candidate.hypothesis_id)
                    for candidate in candidates
                ]
            )
        return ReviewBatch()


@pytest.mark.anyio
async def test_fake_pipeline_parallel_proposals_targeted_rework_and_artifact(
    tmp_path: Path,
) -> None:
    components = FakeComponents()
    graph = build_hypothesis_graph(components=components, artifact_root=tmp_path)
    result = await graph.ainvoke(
        {
            "run_id": "test-run",
            "brief": ResearchBrief(question="Does intervention A change outcome B?"),
        }
    )

    assert components.pattern_calls == 1
    assert components.mechanism_calls == 1
    assert components.method_calls == 2
    assert result["decisions"][0].route == "method_rework"
    assert result["final_plan"].experiments.methods == ["revised"]
    assert (
        result["final_plan"].problem_statement
        == "Does intervention A change outcome B?"
    )
    assert (tmp_path / "test-run" / "final_plan.json").is_file()


class EvidenceReworkComponents(FakeComponents):
    def __init__(self) -> None:
        super().__init__()
        self.curator_calls = 0

    async def curate_evidence(self, brief, issues=None):
        self.curator_calls += 1
        return _evidence("f1" if self.curator_calls == 1 else "f2")

    async def discover_patterns(self, evidence, brief):
        self.pattern_calls += 1
        fact_id = evidence.facts[0].fact_id
        return HypothesisBatch(candidates=[_candidate("h-pattern", fact_id)])

    async def reason_mechanisms(self, evidence, brief):
        self.mechanism_calls += 1
        fact_id = evidence.facts[0].fact_id
        return HypothesisBatch(candidates=[_candidate("h-mechanism", fact_id)])

    async def review(self, evidence, candidates, plans):
        self.review_calls += 1
        if self.review_calls == 1:
            return ReviewBatch(
                issues=[
                    ReviewIssue(
                        issue_id="invalid-source",
                        code=IssueCode.INVALID_REFERENCE,
                        severity="error",
                        artifact_id="s1",
                        message="The source identifier cannot be resolved.",
                        required_action="Replace or verify the source.",
                    )
                ]
            )
        return ReviewBatch()


@pytest.mark.anyio
async def test_evidence_rework_repeats_fanout_and_method_design(
    tmp_path: Path,
) -> None:
    components = EvidenceReworkComponents()
    graph = build_hypothesis_graph(components=components, artifact_root=tmp_path)
    result = await graph.ainvoke(
        {
            "run_id": "evidence-rework",
            "brief": ResearchBrief(
                question="Does changed evidence alter intervention A outcome B?"
            ),
        }
    )

    assert result["status"] == "accepted"
    assert components.curator_calls == 2
    assert components.pattern_calls == 2
    assert components.mechanism_calls == 2
    assert components.method_calls == 2
    assert {candidate.supporting_fact_ids[0] for candidate in result["candidates"]} == {
        "f2"
    }


class PersistentIssueComponents(FakeComponents):
    async def review(self, evidence, candidates, plans):
        self.review_calls += 1
        return ReviewBatch(
            issues=[
                _issue(IssueCode.METHOD_MISMATCH, candidate.hypothesis_id)
                for candidate in candidates
            ]
        )


class ChangingPersistentIssueComponents(PersistentIssueComponents):
    async def design_methods(self, evidence, candidates, issues=None):
        self.method_calls += 1
        return ExperimentPlanBatch(
            plans=[
                _plan(candidate.hypothesis_id, f"revision-{self.method_calls}")
                for candidate in candidates
            ]
        )


@pytest.mark.anyio
async def test_stalled_run_halts_without_final_plan(tmp_path: Path) -> None:
    components = PersistentIssueComponents()
    graph = build_hypothesis_graph(components=components, artifact_root=tmp_path)
    result = await graph.ainvoke(
        {
            "run_id": "halted-run",
            "brief": ResearchBrief(
                question="Does intervention A change outcome B under unresolved errors?"
            ),
        }
    )

    assert result["status"] == "halted"
    assert result["halted"].reason == "stalled"
    assert "final_plan" not in result
    assert not (tmp_path / "halted-run" / "final_plan.json").exists()
    assert (tmp_path / "halted-run" / "halted.json").is_file()


@pytest.mark.anyio
async def test_exhausted_run_halts_without_final_plan(tmp_path: Path) -> None:
    components = ChangingPersistentIssueComponents()
    graph = build_hypothesis_graph(components=components, artifact_root=tmp_path)
    result = await graph.ainvoke(
        {
            "run_id": "exhausted-run",
            "brief": ResearchBrief(
                question="Does intervention A change outcome B under repeated revisions?"
            ),
        }
    )

    assert components.method_calls == MAX_REVISIONS + 1
    assert result["status"] == "halted"
    assert result["halted"].reason == "revision_limit"
    assert "final_plan" not in result
    assert not (tmp_path / "exhausted-run" / "final_plan.json").exists()


def test_artifact_validator_checks_cross_artifact_references_and_plans() -> None:
    candidate = _candidate("h-pattern")
    candidate = candidate.model_copy(
        update={
            "supporting_fact_ids": ["missing-fact"],
            "conflicting_fact_ids": ["also-missing"],
            "derivation_steps": [
                DerivationStep(
                    step_id="step-invalid",
                    premise_ids=["future-step"],
                    conclusion="Invalid derivation",
                )
            ],
        }
    )
    issues = validate_artifacts(
        {
            "evidence_graph": _evidence(),
            "candidates": [candidate],
            "experiment_plans": [],
        }
    )
    assert {
        (issue.code, issue.artifact_id)
        for issue in issues
    } >= {
        (IssueCode.UNSUPPORTED_CLAIM, "h-pattern"),
        (IssueCode.UNSUPPORTED_CLAIM, "h-pattern:derivation"),
        (IssueCode.METHOD_MISMATCH, "h-pattern"),
    }
    assert all(issue.issue_id.startswith("validator-") for issue in issues)


def test_artifact_validator_checks_design_datasets_sources_and_deduplicates() -> None:
    invalid_plan = ExperimentPlan.model_construct(
        hypothesis_id="h-pattern",
        technical_details=["detail"],
        datasets=[DatasetSpec(name="unknown", role="source", verified=False)],
        methods=["method"],
        baselines=[],
        metrics=[],
        ablations=[],
        statistical_tests=[],
        resource_estimate="unknown",
        expected_results="unknown",
    )
    deterministic = validate_artifacts(
        {
            "evidence_graph": _evidence(source_verified=False),
            "candidates": [_candidate("h-pattern")],
            "experiment_plans": [invalid_plan],
        }
    )
    assert {issue.code for issue in deterministic} >= {
        IssueCode.INVALID_REFERENCE,
        IssueCode.DATA_UNAVAILABLE,
        IssueCode.INSUFFICIENT_BASELINE,
    }
    duplicate = _issue(IssueCode.DATA_UNAVAILABLE)
    merged = merge_review_issues([duplicate], deterministic)
    assert (
        len(
            [
                issue
                for issue in merged
                if issue.code == IssueCode.DATA_UNAVAILABLE
                and issue.artifact_id == "h-pattern"
            ]
        )
        == 1
    )
    assert next(
        issue for issue in merged if issue.code == IssueCode.DATA_UNAVAILABLE
    ).issue_id.startswith("validator-")


def test_artifact_validator_allows_unverified_proposed_target_data() -> None:
    target_plan = _plan("h-pattern").model_copy(
        update={
            "datasets": [
                DatasetSpec(
                    name="Measurements to be collected",
                    role="target",
                    features=["latency", "success_rate"],
                    verified=False,
                )
            ]
        }
    )
    issues = validate_artifacts(
        {
            "evidence_graph": _evidence(),
            "candidates": [_candidate("h-pattern")],
            "experiment_plans": [target_plan],
        }
    )
    assert all(issue.code != IssueCode.DATA_UNAVAILABLE for issue in issues)


def test_artifact_validator_rejects_off_topic_candidates() -> None:
    issues = validate_artifacts(
        {
            "brief": ResearchBrief(
                question="Can uncertainty verification improve LLM tool reliability?",
                seed_queries=["LLM tool reliability uncertainty verification"],
            ),
            "evidence_graph": _evidence(),
            "candidates": [_candidate("h-pattern")],
            "experiment_plans": [_plan("h-pattern")],
        }
    )
    assert any(issue.code == IssueCode.OFF_TOPIC for issue in issues)


def test_artifact_validator_requires_page_for_local_pdf_evidence() -> None:
    local_evidence = EvidenceGraph(
        sources=[
            SourceRecord(
                source_id="local:paper",
                source_type="local_pdf",
                title="Local paper",
                identifier="paper",
                verified=True,
                metadata={"file_path": "paper.pdf"},
            )
        ],
        facts=[
            EvidenceFact(
                fact_id="local-fact",
                claim="A local finding",
                quote="A local finding.",
                source_id="local:paper",
                page=None,
                confidence=0.9,
            )
        ],
    )
    issues = validate_artifacts(
        {
            "evidence_graph": local_evidence,
            "candidates": [_candidate("h-pattern", "local-fact")],
            "experiment_plans": [_plan("h-pattern")],
        }
    )
    assert any(
        issue.code == IssueCode.MISSING_EVIDENCE_LOCATOR for issue in issues
    )


def test_model_reference_issue_is_reclassified_unless_it_targets_a_source() -> None:
    candidate_issue = ReviewIssue(
        issue_id="model-candidate-reference",
        code=IssueCode.INVALID_REFERENCE,
        severity="error",
        artifact_id="h-pattern",
        message="The numeric prediction is not reported by either cited fact.",
        required_action="Remove the unsupported numeric claim.",
    )
    source_issue = ReviewIssue(
        issue_id="model-source-reference",
        code=IssueCode.INVALID_REFERENCE,
        severity="error",
        artifact_id="s1",
        message="The arXiv identifier cannot be resolved.",
        required_action="Replace the source.",
    )
    false_bibliographic_issue = ReviewIssue(
        issue_id="model-false-bibliographic",
        code=IssueCode.INVALID_REFERENCE,
        severity="error",
        artifact_id="h-pattern",
        message="The verified arXiv identifier uses an invalid format.",
        required_action="Replace the source.",
    )
    normalized = normalize_model_review_issues(
        _evidence(), [candidate_issue, source_issue, false_bibliographic_issue]
    )
    assert normalized[0].code == IssueCode.UNSUPPORTED_CLAIM
    assert normalized[1].code == IssueCode.INVALID_REFERENCE
    assert all(
        issue.issue_id != "model-false-bibliographic" for issue in normalized
    )


@pytest.mark.anyio
async def test_reference_not_found_is_unverified_with_mocked_http() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            text=(
                '<?xml version="1.0"?>'
                '<feed xmlns="http://www.w3.org/2005/Atom"></feed>'
            ),
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        reference = await resolve_reference("2401.99999", client=client)
    assert reference.arxiv_id == "2401.99999"
    assert reference.verified is False


@pytest.mark.anyio
async def test_reference_title_mismatch_is_not_verified() -> None:
    atom = """<?xml version="1.0"?>
    <feed xmlns="http://www.w3.org/2005/Atom">
      <entry>
        <id>https://arxiv.org/abs/2401.00001v1</id>
        <title>Completely Unrelated Quantum Hardware Results</title>
        <published>2024-01-01T00:00:00Z</published>
        <author><name>A. Researcher</name></author>
        <summary>Unrelated abstract.</summary>
      </entry>
    </feed>"""

    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text=atom)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        reference = await resolve_reference(
            "Graph neural networks for molecule prediction", client=client
        )
    assert reference.title == "Completely Unrelated Quantum Hardware Results"
    assert reference.verified is False


@pytest.mark.anyio
async def test_production_retrieval_adapters_normalize_evidence() -> None:
    async def local_handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/search"
        return httpx.Response(
            200,
            json={
                "results": [
                    {
                        "content": "Quoted local finding. It has complete context.",
                        "distance": 0.2,
                        "metadata": {
                            "paper_id": "paper-1",
                            "title": "Local Paper",
                            "section": "results",
                            "page": 3,
                            "year": "2025",
                            "file_path": "paper.pdf",
                        },
                    },
                    {
                        "content": "Unrelated result from a distant embedding.",
                        "distance": 0.8,
                        "metadata": {
                            "paper_id": "paper-2",
                            "title": "Unrelated Paper",
                            "section": "discussion",
                            "page": 7,
                            "file_path": "unrelated.pdf",
                        },
                    },
                ]
            },
        )

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(local_handler)
    ) as client:
        local = await LocalRagRetrievalAdapter(
            backend_url="http://backend.test", client=client
        ).retrieve("finding", 3)
    assert len(local.sources) == 1
    assert len(local.facts) == 1
    assert local.sources[0].source_id == "local:paper-1"
    assert local.facts[0].quote == "Quoted local finding. It has complete context."
    assert local.facts[0].page == 3
    assert local.facts[0].source_id == local.sources[0].source_id

    calls = []

    async def fake_fetch(params, client=None):
        calls.append(params)
        return [
            {
                "arxiv_id": "2401.00001",
                "title": "Tool Reliability for LLM Agents",
                "url": "https://arxiv.org/abs/2401.00001",
                "authors": ["Author"],
                "year": 2024,
                "abstract": "Quoted arXiv abstract about reliable tool use.",
            },
            {
                "arxiv_id": "2401.00002",
                "title": "Regional Climate Scenarios",
                "url": "https://arxiv.org/abs/2401.00002",
                "authors": ["Other Author"],
                "year": 2024,
                "abstract": "Projected rainfall under regional warming.",
            },
        ]

    arxiv = await ArxivRetrievalAdapter(fetcher=fake_fetch).retrieve(
        "LLM agent tool reliability", 4
    )
    assert calls[0]["max_results"] == 4
    assert len(arxiv.sources) == 1
    assert arxiv.sources[0].verified is True
    assert arxiv.facts[0].quote == "Quoted arXiv abstract about reliable tool use."


class CapturingStructuredLLM:
    def __init__(self) -> None:
        self.messages = None

    def with_structured_output(self, schema):
        return self

    async def ainvoke(self, messages):
        self.messages = messages
        return HypothesisBatch(candidates=[_candidate("captured")])


@pytest.mark.anyio
async def test_every_structured_call_carries_task_envelope() -> None:
    llm = CapturingStructuredLLM()
    components = StructuredKernelComponents(llm=llm, retrieval_adapters={})
    brief = ResearchBrief(question="Does intervention A change outcome B?")
    await components.discover_patterns(_evidence(), brief)
    payload = json.loads(llm.messages[1].content)
    envelope = payload["task_envelope"]
    assert envelope["agent_role"] == "pattern_discovery"
    assert envelope["allowed_tools"] == []
    assert envelope["budget"] == {"max_model_calls": 1, "max_tool_calls": 0}
    assert envelope["input_version"] == "scientific-v1"
    assert envelope["acceptance_criteria"]
    assert payload["artifact_input"]["brief"]["question"] == brief.question
    assert "constructive causal" in llm.messages[0].content


@pytest.mark.anyio
async def test_curator_preserves_retrieved_quotes_without_rewriting() -> None:
    class RetrievalOnly:
        async def retrieve(self, query: str, max_results: int) -> EvidenceGraph:
            assert query == "fixed evidence query"
            assert max_results > 0
            return _evidence()

    class ModelMustNotRun:
        def with_structured_output(self, _schema):
            raise AssertionError("seeded retrieval must not rewrite evidence with an LLM")

    components = StructuredKernelComponents(
        llm=ModelMustNotRun(),
        retrieval_adapters={"local_rag": RetrievalOnly()},
    )
    evidence = await components.curate_evidence(
        ResearchBrief(
            question="Does intervention A change outcome B?",
            seed_queries=["fixed evidence query"],
        )
    )
    assert evidence.facts[0].quote == _evidence().facts[0].quote


def test_evidence_merge_preserves_source_type_diversity() -> None:
    local_sources = []
    local_facts = []
    for index in range(3):
        source_id = f"local:{index}"
        local_sources.append(
            SourceRecord(
                source_id=source_id,
                source_type="local_pdf",
                title=f"Local {index}",
                identifier=str(index),
                verified=True,
                metadata={"relevance_score": 0.9 - index * 0.1},
            )
        )
        local_facts.append(
            EvidenceFact(
                fact_id=f"local-fact-{index}",
                claim="Relevant local evidence",
                quote="Relevant local evidence.",
                source_id=source_id,
                page=1,
                confidence=0.9,
            )
        )
    arxiv = _evidence()
    arxiv.sources[0].metadata["relevance_score"] = 0.8

    merged = _merge_evidence(
        [
            EvidenceGraph(sources=local_sources, facts=local_facts),
            arxiv,
        ],
        max_sources=2,
    )
    assert {source.source_type for source in merged.sources} == {
        "local_pdf",
        "arxiv",
    }


@pytest.mark.anyio
async def test_dataset_metadata_uses_official_api_response() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "huggingface.co":
            return httpx.Response(
                200,
                json={
                    "id": "org/data",
                    "sha": "abc123",
                    "tags": ["task_categories:text-classification"],
                    "cardData": {"license": "apache-2.0"},
                },
            )
        assert request.url.host == "datasets-server.huggingface.co"
        return httpx.Response(
            200,
            json={
                "dataset_info": {
                    "default": {
                        "features": {"text": {}, "label": {}},
                        "splits": {
                            "train": {"num_examples": 80},
                            "test": {"num_examples": 20},
                        },
                    }
                }
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        dataset = await resolve_dataset("org/data", role="target", client=client)
    assert dataset.verified is True
    assert dataset.version == "abc123"
    assert dataset.license == "apache-2.0"
    assert dataset.features == ["label", "text"]
    assert dataset.sample_size == 100


@pytest.mark.anyio
async def test_dataset_metadata_normalizes_license_lists() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "datasets-server.huggingface.co":
            return httpx.Response(
                200,
                json={
                    "dataset_info": {
                        "default": {
                            "features": {"sentence": {}, "label": {}},
                            "splits": {"train": {"num_examples": 100}},
                        }
                    }
                },
            )
        return httpx.Response(
            200,
            json={
                "id": "nyu-mll/glue",
                "sha": "abc123",
                "tags": [],
                "cardData": {"license": ["other", "apache-2.0"]},
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        dataset = await resolve_dataset("nyu-mll/glue", client=client)
    assert dataset.verified is True
    assert dataset.license == "other, apache-2.0"


@pytest.mark.anyio
async def test_dataset_repo_without_loadable_data_is_unverified() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "huggingface.co":
            return httpx.Response(
                200,
                json={
                    "id": "org/metadata-only",
                    "sha": "abc123",
                    "cardData": {"license": "apache-2.0"},
                },
            )
        return httpx.Response(
            500,
            json={"error": "No (supported) data files found in org/metadata-only"},
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        dataset = await resolve_dataset("org/metadata-only", client=client)
    assert dataset.verified is False


@pytest.mark.anyio
@pytest.mark.parametrize("status_code", [401, 403, 404])
async def test_unavailable_dataset_is_unverified(status_code: int) -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status_code)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        dataset = await resolve_dataset("missing/data", client=client)
    assert dataset.verified is False
    assert dataset.name == "missing/data"


def test_scientific_checks_are_deterministic_and_reject_unknown_checks() -> None:
    request = {
        "check_type": "proportion_sample_size",
        "proportion": 0.5,
        "margin_error": 0.05,
        "confidence": 0.95,
    }
    first = run_scientific_check(request)
    second = run_scientific_check(request)
    assert first == second
    assert first.outputs["sample_size"] == 385

    effect = run_scientific_check(
        {
            "check_type": "cohen_d",
            "mean_a": 2,
            "mean_b": 1,
            "standard_deviation_a": 2,
            "standard_deviation_b": 2,
        }
    )
    assert effect.outputs["cohen_d"] == 0.5

    interval = run_scientific_check(
        {
            "check_type": "confidence_interval",
            "statistic": "mean",
            "estimate": 10,
            "sample_size": 100,
            "standard_deviation": 2,
        }
    )
    assert interval.outputs["lower"] < 10 < interval.outputs["upper"]

    resources = run_scientific_check(
        {
            "check_type": "resource_calculation",
            "items": 7200,
            "seconds_per_item": 1,
            "workers": 2,
        }
    )
    assert resources.outputs["wall_hours"] == 1

    with pytest.raises(ValidationError):
        run_scientific_check({"check_type": "execute_python", "code": "1 + 1"})


def test_ablation_metrics_are_deterministic_and_model_independent() -> None:
    strong = evaluate_artifacts(
        {
            "evidence_graph": _evidence(),
            "candidates": [_candidate("h-pattern")],
            "experiment_plans": [_plan("h-pattern")],
            "review_issues": [],
        }
    )
    weak_candidate = _candidate("h-baseline").model_copy(
        update={"supporting_fact_ids": ["invented-fact"]}
    )
    weak = evaluate_artifacts(
        {
            "evidence_graph": _evidence(source_verified=False),
            "candidates": [weak_candidate],
            "experiment_plans": [],
            "review_issues": [_issue(IssueCode.UNSUPPORTED_CLAIM)],
        }
    )
    assert strong.evidence_coverage > weak.evidence_coverage
    assert strong.experiment_completeness > weak.experiment_completeness
    assert strong.unresolved_error_count < weak.unresolved_error_count
