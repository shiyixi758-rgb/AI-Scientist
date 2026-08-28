from __future__ import annotations

import hashlib
from pathlib import Path

import httpx
import pytest

from agent.artifact_validator import normalize_model_review_issues
from agent.evidence_packs import (
    CuratedArxivSource,
    _verify_pdf_checksums,
    load_evidence_pack_manifest,
    resolve_evidence_pack,
)
from agent.hypothesis_graph import StructuredKernelComponents, build_hypothesis_graph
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
from agent.services.datasets import ground_dataset_specs
from agent.services.scientific_checks import run_scientific_check

PACK_ID = "uncertainty-tool-reliability-v1"
QUESTION = (
    "Can uncertainty-aware verification improve tool-calling reliability "
    "in large language model agents?"
)


def test_demo_evidence_pack_is_versioned_and_specific() -> None:
    pack = load_evidence_pack_manifest(PACK_ID)
    assert pack.pack_id == PACK_ID
    assert pack.version == "1.0.0"
    assert pack.brief.question == QUESTION
    assert len(pack.arxiv_sources) >= 4
    assert all(
        len(source.pdf_sha256) == 64 and source.evidence_page == 1
        for source in pack.arxiv_sources
    )
    assert {
        dataset.name for dataset in pack.datasets
    } >= {"tuandunghcmut/toolbench-v1"}


@pytest.mark.anyio
async def test_pdf_checksum_verification_fails_closed() -> None:
    content = b"%PDF-1.7 verified fixture"
    source = CuratedArxivSource(
        identifier="2504.20168",
        title="Verified paper",
        pdf_sha256=hashlib.sha256(content).hexdigest(),
        evidence_page=1,
    )

    async def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=content,
            headers={"content-type": "application/pdf"},
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        await _verify_pdf_checksums([source], client)
        with pytest.raises(ValueError, match="checksum changed"):
            await _verify_pdf_checksums(
                [source.model_copy(update={"pdf_sha256": "0" * 64})],
                client,
            )


@pytest.mark.anyio
async def test_demo_evidence_pack_fails_closed_and_uses_official_metadata() -> None:
    pack = load_evidence_pack_manifest(PACK_ID)

    async def fetcher(params, client=None):
        requested = params["id_list"].split(",")
        return [
            {
                "arxiv_id": source.identifier,
                "title": source.title,
                "year": 2026,
                "authors": ["Verified Author"],
                "abstract": (
                    "Tool-using agents need calibrated confidence. "
                    "Verification can reduce unreliable tool calls. "
                    * 20
                ),
                "url": f"https://arxiv.org/abs/{source.identifier}",
            }
            for source in pack.arxiv_sources
            if source.identifier in requested
        ]

    async def dataset_resolver(name, *, role="source", client=None):
        return DatasetSpec(
            name=name,
            role=role,
            url=f"https://huggingface.co/datasets/{name}",
            version="official-sha",
            license="apache-2.0",
            verified=True,
        )

    evidence = await resolve_evidence_pack(
        PACK_ID,
        ResearchBrief(question=QUESTION, evidence_pack_id=PACK_ID),
        reference_fetcher=fetcher,
        dataset_resolver=dataset_resolver,
        verify_pdfs=False,
    )
    assert all(source.verified for source in evidence.sources)
    assert all(fact.quote.endswith(".") for fact in evidence.facts)
    assert all(len(fact.quote) <= 700 for fact in evidence.facts)
    assert all(fact.page == 1 for fact in evidence.facts)
    assert {
        source.source_type for source in evidence.sources
    } == {"arxiv", "dataset"}

    with pytest.raises(ValueError, match="does not match"):
        await resolve_evidence_pack(
            PACK_ID,
            ResearchBrief(
                question="Does an unrelated intervention change another outcome?",
                evidence_pack_id=PACK_ID,
            ),
            reference_fetcher=fetcher,
            dataset_resolver=dataset_resolver,
            verify_pdfs=False,
        )


@pytest.mark.anyio
async def test_dataset_grounding_does_not_trust_model_verified_flag() -> None:
    evidence = EvidenceGraph(
        sources=[
            SourceRecord(
                source_id="dataset:official/data",
                source_type="dataset",
                title="official/data",
                url="https://huggingface.co/datasets/official/data",
                identifier="official-sha",
                verified=True,
                metadata={
                    "dataset_spec": DatasetSpec(
                        name="official/data",
                        role="source",
                        url="https://huggingface.co/datasets/official/data",
                        version="official-sha",
                        license="apache-2.0",
                        verified=True,
                    ).model_dump(mode="json")
                },
            )
        ]
    )

    async def resolver(name, *, role="source", client=None):
        return DatasetSpec(name=name, role=role, verified=False)

    grounded = await ground_dataset_specs(
        [
            DatasetSpec(name="official/data", role="source", verified=False),
            DatasetSpec(name="invented", role="source", verified=True),
            DatasetSpec(name="measurements", role="target", verified=True),
        ],
        evidence,
        resolver=resolver,
    )
    assert grounded[0].verified is True
    assert grounded[0].version == "official-sha"
    assert grounded[1].verified is False
    assert grounded[2].verified is False


@pytest.mark.anyio
async def test_method_designer_applies_dataset_grounding() -> None:
    class MethodLLM:
        def with_structured_output(self, _schema):
            return self

        async def ainvoke(self, _messages):
            plan = _golden_plan("golden-pattern").model_copy(
                update={
                    "datasets": [
                        DatasetSpec(
                            name="invented-dataset",
                            role="source",
                            verified=True,
                        )
                    ]
                }
            )
            return ExperimentPlanBatch(plans=[plan])

    components = StructuredKernelComponents(llm=MethodLLM(), retrieval_adapters={})
    batch = await components.design_methods(
        _golden_evidence(),
        [_golden_candidate()],
    )
    assert batch.plans[0].datasets[0].verified is False


def test_verified_datasets_override_conflicting_model_review() -> None:
    issue = ReviewIssue(
        issue_id="model-data-error",
        code=IssueCode.DATA_UNAVAILABLE,
        severity="error",
        artifact_id="golden-pattern",
        message="The source dataset is unverified.",
        required_action="Verify the dataset.",
    )
    normalized = normalize_model_review_issues(
        _golden_evidence(),
        [issue],
        [_golden_plan("golden-pattern")],
    )
    assert normalized == []


def test_semantically_invalid_check_reaches_deterministic_validator() -> None:
    payload = _golden_plan("invalid-check").model_dump(mode="json")
    payload["scientific_checks"] = [
        {
            "check_type": "cohen_d",
            "mean_a": 1.0,
            "mean_b": 1.0,
            "standard_deviation_a": 0.0,
            "standard_deviation_b": 0.0,
        }
    ]
    validated = ExperimentPlan.model_validate(payload)
    with pytest.raises(ValueError, match="standard deviations"):
        run_scientific_check(validated.scientific_checks[0])


class GoldenComponents:
    async def curate_evidence(self, brief, issues=None):
        return _golden_evidence()

    async def discover_patterns(self, evidence, brief):
        return HypothesisBatch(candidates=[_golden_candidate()])

    async def reason_mechanisms(self, evidence, brief):
        return HypothesisBatch(candidates=[_golden_candidate("golden-mechanism")])

    async def design_methods(self, evidence, candidates, issues=None):
        return ExperimentPlanBatch(
            plans=[_golden_plan(candidate.hypothesis_id) for candidate in candidates]
        )

    async def revise_candidates(self, evidence, candidates, issues, brief):
        raise AssertionError("golden artifacts must not require rework")

    async def review(self, evidence, candidates, plans):
        return ReviewBatch()


@pytest.mark.anyio
async def test_golden_demo_pipeline_produces_valid_complete_plan(
    tmp_path: Path,
) -> None:
    graph = build_hypothesis_graph(
        components=GoldenComponents(),
        artifact_root=tmp_path,
    )
    result = await graph.ainvoke(
        {
            "run_id": "golden-demo",
            "brief": ResearchBrief(question=QUESTION),
        }
    )
    assert result["status"] == "accepted"
    assert result["review_issues"] == []
    assert result["final_plan"].results[0].check_type == "proportion_sample_size"
    assert result["final_plan"].results[0].hypothesis_id == "golden-mechanism"
    assert result["final_plan"].results[0].outputs["sample_size"] == 385
    assert result["final_plan"].datasets[0].verified is True
    assert (tmp_path / "golden-demo" / "final_plan.json").is_file()


def _golden_evidence() -> EvidenceGraph:
    return EvidenceGraph(
        sources=[
            SourceRecord(
                source_id="arxiv:2504.20168",
                source_type="arxiv",
                title=(
                    "MICE for CATs: Model-Internal Confidence Estimation "
                    "for Calibrating Agents with Tools"
                ),
                url="https://arxiv.org/abs/2504.20168",
                identifier="2504.20168",
                authors=["Verified Author"],
                year=2025,
                verified=True,
            ),
            SourceRecord(
                source_id="dataset:tuandunghcmut/toolbench-v1",
                source_type="dataset",
                title="tuandunghcmut/toolbench-v1",
                url="https://huggingface.co/datasets/tuandunghcmut/toolbench-v1",
                identifier="official-sha",
                verified=True,
            ),
        ],
        facts=[
            EvidenceFact(
                fact_id="fact:calibration",
                claim="Calibrated confidence can guide whether an agent calls a tool.",
                quote="Calibrated confidence can guide whether an agent calls a tool.",
                source_id="arxiv:2504.20168",
                section="abstract",
                confidence=1.0,
                extraction_method="arxiv-abstract",
            )
        ],
    )


def _golden_candidate(
    hypothesis_id: str = "golden-pattern",
) -> HypothesisCandidate:
    return HypothesisCandidate(
        hypothesis_id=hypothesis_id,
        title="Uncertainty-triggered verification for reliable tool calling",
        statement=(
            "Triggering deterministic verification on low-confidence tool calls "
            "improves execution reliability."
        ),
        reasoning_type=ReasoningType.INDUCTIVE,
        supporting_fact_ids=["fact:calibration"],
        derivation_steps=[
            DerivationStep(
                step_id=f"step-{hypothesis_id}",
                premise_ids=["fact:calibration"],
                conclusion=(
                    "Confidence can gate deterministic verification before execution."
                ),
            )
        ],
        prediction=(
            "The gated system has a higher valid-call proportion than an ungated system."
        ),
        falsification_criteria=[
            "The 95% confidence interval for the improvement includes zero."
        ],
        scope_conditions=["Function-calling tasks with executable validators"],
        novelty_rationale="Couples calibrated uncertainty to selective verification.",
    )


def _golden_plan(hypothesis_id: str) -> ExperimentPlan:
    return ExperimentPlan(
        hypothesis_id=hypothesis_id,
        technical_details=["Calibrate confidence on a held-out split."],
        datasets=[
            DatasetSpec(
                name="tuandunghcmut/toolbench-v1",
                role="source",
                url="https://huggingface.co/datasets/tuandunghcmut/toolbench-v1",
                version="official-sha",
                license="apache-2.0",
                verified=True,
            )
        ],
        methods=["Compare uncertainty-gated and ungated tool execution."],
        baselines=["Ungated tool execution"],
        metrics=["Valid-call proportion", "Expected calibration error"],
        statistical_tests=["Two-proportion confidence interval"],
        scientific_checks=[
            {
                "check_type": "proportion_sample_size",
                "proportion": 0.5,
                "margin_error": 0.05,
                "confidence": 0.95,
            }
        ],
        resource_estimate="385 independently sampled tool-calling tasks",
        expected_results="A positive reliability difference with calibrated confidence.",
    )
