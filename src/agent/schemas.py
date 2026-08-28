"""Versioned scientific artifacts exchanged by the research agents."""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field, model_validator

SCHEMA_VERSION = "scientific-v1"


class StrictModel(BaseModel):
    """Base model that rejects silent contract drift between agents."""

    model_config = {"extra": "forbid"}


class ResearchBrief(StrictModel):
    question: str = Field(min_length=8)
    domain: str = "computer_science"
    constraints: list[str] = Field(default_factory=list)
    seed_queries: list[str] = Field(default_factory=list)
    max_sources: int = Field(default=12, ge=2, le=30)
    evidence_pack_id: str | None = None


class EvidenceSearchPlan(StrictModel):
    """Bounded query plan produced only when the brief lacks usable queries."""

    queries: list[str] = Field(min_length=1, max_length=3)


class SourceRecord(StrictModel):
    source_id: str
    source_type: Literal["local_pdf", "arxiv", "web", "dataset"]
    title: str
    url: str | None = None
    identifier: str | None = None
    authors: list[str] = Field(default_factory=list)
    year: int | None = None
    verified: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)


class EvidenceFact(StrictModel):
    fact_id: str
    claim: str
    quote: str = Field(min_length=1)
    source_id: str
    section: str | None = None
    page: int | None = Field(default=None, ge=1)
    confidence: float = Field(ge=0.0, le=1.0)
    stance: Literal["supports", "contradicts", "context"] = "context"
    extraction_method: str = "qwen-grounded-extraction"


class EvidenceRelation(StrictModel):
    source_fact_id: str
    target_fact_id: str
    relation: Literal[
        "supports", "contradicts", "extends", "same_finding", "method_transfer"
    ]
    rationale: str


class EvidenceGraph(StrictModel):
    sources: list[SourceRecord] = Field(default_factory=list)
    facts: list[EvidenceFact] = Field(default_factory=list)
    relations: list[EvidenceRelation] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_references(self) -> EvidenceGraph:
        source_ids = {source.source_id for source in self.sources}
        missing_sources = {
            fact.source_id for fact in self.facts if fact.source_id not in source_ids
        }
        if missing_sources:
            raise ValueError(f"facts reference missing sources: {sorted(missing_sources)}")
        fact_ids = {fact.fact_id for fact in self.facts}
        missing_facts = {
            fact_id
            for relation in self.relations
            for fact_id in (relation.source_fact_id, relation.target_fact_id)
            if fact_id not in fact_ids
        }
        if missing_facts:
            raise ValueError(
                f"relations reference missing facts: {sorted(missing_facts)}"
            )
        return self


class ReasoningType(StrEnum):
    INDUCTIVE = "inductive"
    DEDUCTIVE = "deductive"


class DerivationStep(StrictModel):
    step_id: str
    premise_ids: list[str] = Field(min_length=1)
    conclusion: str


class HypothesisCandidate(StrictModel):
    hypothesis_id: str
    title: str
    statement: str
    reasoning_type: ReasoningType
    supporting_fact_ids: list[str] = Field(min_length=1)
    conflicting_fact_ids: list[str] = Field(default_factory=list)
    derivation_steps: list[DerivationStep] = Field(min_length=1)
    prediction: str
    falsification_criteria: list[str] = Field(min_length=1)
    scope_conditions: list[str] = Field(min_length=1)
    novelty_rationale: str
    status: Literal["proposed", "needs_revision", "accepted", "rejected"] = "proposed"


class HypothesisBatch(StrictModel):
    """Structured output for one independent hypothesis proposer."""

    candidates: list[HypothesisCandidate] = Field(min_length=1, max_length=4)


class DatasetSpec(StrictModel):
    name: str
    role: Literal["source", "target"]
    url: str | None = None
    version: str | None = None
    license: str | None = None
    features: list[str] = Field(default_factory=list)
    labels: list[str] = Field(default_factory=list)
    sample_size: int | None = Field(default=None, ge=1)
    verified: bool = False


class ProportionSampleSizeCheck(StrictModel):
    check_type: Literal["proportion_sample_size"]
    proportion: float
    margin_error: float
    confidence: float = 0.95


class MeanSampleSizeCheck(StrictModel):
    check_type: Literal["mean_sample_size"]
    standard_deviation: float
    margin_error: float
    confidence: float = 0.95


class ConfidenceIntervalCheck(StrictModel):
    check_type: Literal["confidence_interval"]
    statistic: Literal["proportion", "mean"]
    estimate: float
    sample_size: int
    confidence: float = 0.95
    standard_deviation: float | None = None


class CohenDEffectSizeCheck(StrictModel):
    check_type: Literal["cohen_d"]
    mean_a: float
    mean_b: float
    standard_deviation_a: float
    standard_deviation_b: float


class ResourceCalculationCheck(StrictModel):
    check_type: Literal["resource_calculation"]
    items: int
    seconds_per_item: float
    workers: int = 1


ScientificCheckRequest = Annotated[
    ProportionSampleSizeCheck
    | MeanSampleSizeCheck
    | ConfidenceIntervalCheck
    | CohenDEffectSizeCheck
    | ResourceCalculationCheck,
    Field(discriminator="check_type"),
]


class ExperimentPlan(StrictModel):
    hypothesis_id: str
    technical_details: list[str] = Field(min_length=1)
    datasets: list[DatasetSpec] = Field(min_length=1)
    methods: list[str] = Field(min_length=1)
    baselines: list[str] = Field(min_length=1)
    metrics: list[str] = Field(min_length=1)
    ablations: list[str] = Field(default_factory=list)
    statistical_tests: list[str] = Field(min_length=1)
    scientific_checks: list[ScientificCheckRequest] = Field(
        default_factory=list,
        max_length=3,
    )
    resource_estimate: str
    expected_results: str


class ExperimentPlanBatch(StrictModel):
    """Structured output from the method designer."""

    plans: list[ExperimentPlan] = Field(min_length=1)


class IssueCode(StrEnum):
    UNSUPPORTED_CLAIM = "UNSUPPORTED_CLAIM"
    CONTRADICTED = "CONTRADICTED"
    NOT_FALSIFIABLE = "NOT_FALSIFIABLE"
    OFF_TOPIC = "OFF_TOPIC"
    MISSING_EVIDENCE_LOCATOR = "MISSING_EVIDENCE_LOCATOR"
    MISSING_FEASIBILITY_RESULT = "MISSING_FEASIBILITY_RESULT"
    DATA_UNAVAILABLE = "DATA_UNAVAILABLE"
    INVALID_REFERENCE = "INVALID_REFERENCE"
    METHOD_MISMATCH = "METHOD_MISMATCH"
    INSUFFICIENT_BASELINE = "INSUFFICIENT_BASELINE"


class ReviewIssue(StrictModel):
    issue_id: str
    code: IssueCode
    severity: Literal["warning", "error"]
    artifact_id: str
    message: str
    required_action: str
    resolved: bool = False


class ReviewBatch(StrictModel):
    """Structured output from the independent falsification reviewer."""

    issues: list[ReviewIssue] = Field(default_factory=list)


class HaltedRun(StrictModel):
    """Terminal artifact for a run that cannot safely compile a report."""

    run_id: str
    status: Literal["halted"] = "halted"
    reason: Literal["stalled", "revision_limit"]
    unresolved_issues: list[ReviewIssue] = Field(min_length=1)


class DecisionLog(StrictModel):
    iteration: int = Field(ge=0)
    route: str
    reason_codes: list[str]
    input_hash: str
    output_hash: str | None = None


class Reference(StrictModel):
    reference_id: str
    title: str
    authors: list[str]
    year: int | None = None
    url: str
    doi: str | None = None
    arxiv_id: str | None = None
    verified: bool


class ValidationResult(StrictModel):
    hypothesis_id: str | None = None
    check_type: str
    mode: Literal["derived", "simulated", "executed"]
    inputs: dict[str, float | int | str]
    assumptions: list[str]
    formula: str | None = None
    outputs: dict[str, float | int | str]


class ScientificResearchPlan(StrictModel):
    problem_statement: str
    rationale: list[DerivationStep]
    technical_details: list[str]
    datasets: list[DatasetSpec]
    paper_title: str
    paper_abstract: str
    methods: list[str]
    experiments: ExperimentPlan
    results: list[ValidationResult]
    references: list[Reference]

    @model_validator(mode="after")
    def verified_references_only(self) -> ScientificResearchPlan:
        if any(not reference.verified for reference in self.references):
            raise ValueError("final plan contains unverified references")
        return self


class TaskBudget(StrictModel):
    max_model_calls: int = Field(default=1, ge=1, le=5)
    max_tool_calls: int = Field(default=3, ge=0, le=20)


class TaskEnvelope(StrictModel):
    task_id: str
    agent_role: str
    input_version: str = SCHEMA_VERSION
    allowed_tools: list[str]
    budget: TaskBudget = Field(default_factory=TaskBudget)
    acceptance_criteria: list[str] = Field(min_length=1)


class AgentArtifact(StrictModel):
    artifact_id: str
    producer: str
    schema_version: str = SCHEMA_VERSION
    payload_hash: str
    payload: dict[str, Any]
