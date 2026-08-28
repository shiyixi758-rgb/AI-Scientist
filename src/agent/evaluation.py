"""Deterministic quality metrics for single-model versus kernel ablations."""

from __future__ import annotations

from dataclasses import dataclass

from agent.state import HypothesisPipelineState


@dataclass(frozen=True)
class QualityMetrics:
    evidence_coverage: float
    invalid_reference_count: int
    falsifiability_completeness: float
    experiment_completeness: float
    unresolved_error_count: int


def evaluate_artifacts(state: HypothesisPipelineState) -> QualityMetrics:
    """Score artifacts without asking their generating model to judge itself."""
    evidence = state.get("evidence_graph")
    fact_ids = {fact.fact_id for fact in evidence.facts} if evidence else set()
    source_by_id = (
        {source.source_id: source for source in evidence.sources} if evidence else {}
    )
    candidates = state.get("candidates", [])
    referenced = [
        fact_id
        for candidate in candidates
        for fact_id in (
            candidate.supporting_fact_ids + candidate.conflicting_fact_ids
        )
    ]
    valid_references = [fact_id for fact_id in referenced if fact_id in fact_ids]
    coverage = len(valid_references) / len(referenced) if referenced else 0.0

    referenced_sources = {
        fact.source_id
        for fact in (evidence.facts if evidence else [])
        if fact.fact_id in valid_references
    }
    invalid_reference_count = sum(
        1
        for source_id in referenced_sources
        if source_id not in source_by_id or not source_by_id[source_id].verified
    )

    falsifiable = sum(
        bool(candidate.prediction and candidate.falsification_criteria)
        for candidate in candidates
    )
    falsifiability = falsifiable / len(candidates) if candidates else 0.0

    plans = state.get("experiment_plans", [])
    complete_plans = sum(
        bool(plan.datasets and plan.baselines and plan.metrics and plan.statistical_tests)
        for plan in plans
    )
    experiment_completeness = complete_plans / len(plans) if plans else 0.0
    unresolved = sum(
        issue.severity == "error" and not issue.resolved
        for issue in state.get("review_issues", [])
    )
    return QualityMetrics(
        evidence_coverage=coverage,
        invalid_reference_count=invalid_reference_count,
        falsifiability_completeness=falsifiability,
        experiment_completeness=experiment_completeness,
        unresolved_error_count=unresolved,
    )
