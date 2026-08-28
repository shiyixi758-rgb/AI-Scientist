import pytest
from pydantic import ValidationError

from agent.schemas import (
    DerivationStep,
    EvidenceFact,
    EvidenceGraph,
    EvidenceRelation,
    HypothesisCandidate,
    ReasoningType,
    Reference,
    ScientificResearchPlan,
    SourceRecord,
)
from agent.state import merge_candidates


def _source() -> SourceRecord:
    return SourceRecord(
        source_id="source-1",
        source_type="arxiv",
        title="A real paper",
        url="https://arxiv.org/abs/2401.00001",
        verified=True,
    )


def _candidate(statement: str = "A causes B") -> HypothesisCandidate:
    return HypothesisCandidate(
        hypothesis_id="hypothesis-1",
        title="Testable hypothesis",
        statement=statement,
        reasoning_type=ReasoningType.DEDUCTIVE,
        supporting_fact_ids=["fact-1"],
        derivation_steps=[
            DerivationStep(
                step_id="step-1",
                premise_ids=["fact-1"],
                conclusion=statement,
            )
        ],
        prediction="B increases when A increases",
        falsification_criteria=["No measurable change in B"],
        scope_conditions=["Fixed benchmark and model family"],
        novelty_rationale="Connects two previously separate findings",
    )


def test_evidence_graph_rejects_dangling_source_and_fact_ids() -> None:
    with pytest.raises(ValidationError, match="missing sources"):
        EvidenceGraph(
            facts=[
                EvidenceFact(
                    fact_id="fact-1",
                    claim="Claim",
                    quote="Quoted evidence",
                    source_id="missing",
                    confidence=0.8,
                )
            ]
        )

    with pytest.raises(ValidationError, match="missing facts"):
        EvidenceGraph(
            sources=[_source()],
            facts=[
                EvidenceFact(
                    fact_id="fact-1",
                    claim="Claim",
                    quote="Quoted evidence",
                    source_id="source-1",
                    confidence=0.8,
                )
            ],
            relations=[
                EvidenceRelation(
                    source_fact_id="fact-1",
                    target_fact_id="missing",
                    relation="supports",
                    rationale="Test",
                )
            ],
        )


def test_parallel_candidate_merge_uses_stable_ids() -> None:
    original = _candidate("Original")
    revised = _candidate("Revised")
    merged = merge_candidates([original], [revised])
    assert len(merged) == 1
    assert merged[0].statement == "Revised"


def test_final_plan_rejects_unverified_references() -> None:
    reference = Reference(
        reference_id="ref-1",
        title="Unverified",
        authors=[],
        url="https://example.invalid",
        verified=False,
    )
    with pytest.raises(ValidationError, match="unverified references"):
        ScientificResearchPlan.model_validate(
            {
                "problem_statement": "A concrete limitation",
                "rationale": [],
                "technical_details": [],
                "datasets": [],
                "paper_title": "Title",
                "paper_abstract": "Abstract",
                "methods": [],
                "experiments": {
                    "hypothesis_id": "hypothesis-1",
                    "technical_details": ["detail"],
                    "datasets": [
                        {"name": "target", "role": "target", "features": ["x"]}
                    ],
                    "methods": ["method"],
                    "baselines": ["baseline"],
                    "metrics": ["accuracy"],
                    "statistical_tests": ["bootstrap"],
                    "resource_estimate": "one GPU",
                    "expected_results": "expected only",
                },
                "results": [],
                "references": [reference.model_dump()],
            }
        )
