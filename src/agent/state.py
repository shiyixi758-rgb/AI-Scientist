"""Shared state for the AgentForPaper multi-agent graph."""

from __future__ import annotations

from typing import Annotated, Literal

from langgraph.graph import MessagesState
from typing_extensions import NotRequired, TypedDict

from agent.schemas import (
    DecisionLog,
    EvidenceGraph,
    ExperimentPlan,
    HaltedRun,
    HypothesisCandidate,
    ResearchBrief,
    ReviewIssue,
    ScientificResearchPlan,
    ValidationResult,
)


class InputState(MessagesState):
    """External input schema — only ``messages`` is required from the caller.

    LangGraph Studio and the API use this schema for the input form.
    """


def merge_candidates(
    current: list[HypothesisCandidate] | None,
    incoming: list[HypothesisCandidate] | None,
) -> list[HypothesisCandidate]:
    """Merge parallel candidates by stable id without losing disagreements."""
    merged = {
        candidate.hypothesis_id: candidate
        for candidate in (current or [])
    }
    for candidate in incoming or []:
        merged[candidate.hypothesis_id] = candidate
    return list(merged.values())


class HypothesisInput(TypedDict):
    """External input for the bounded scientific pipeline."""

    brief: ResearchBrief
    run_id: NotRequired[str]


class HypothesisPipelineState(TypedDict, total=False):
    """Run-scoped blackboard; agents exchange artifacts, not chat histories."""

    run_id: str
    brief: ResearchBrief
    evidence_graph: EvidenceGraph
    candidates: Annotated[list[HypothesisCandidate], merge_candidates]
    experiment_plans: list[ExperimentPlan]
    review_issues: list[ReviewIssue]
    scientific_check_issues: list[ReviewIssue]
    validation_results: list[ValidationResult]
    decisions: list[DecisionLog]
    iteration: int
    route: str
    previous_artifact_hash: str
    current_artifact_hash: str
    status: Literal["running", "accepted", "halted"]
    final_plan: ScientificResearchPlan
    halted: HaltedRun
    error: str
