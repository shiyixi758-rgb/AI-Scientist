"""Deterministic LangGraph controller for bounded hypothesis generation."""

from __future__ import annotations

import hashlib
import json
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.types import Overwrite, Send

from agent.artifact_store import ArtifactStore
from agent.artifact_validator import (
    merge_review_issues,
    normalize_model_review_issues,
    validate_artifacts,
)
from agent.evidence_packs import resolve_evidence_pack
from agent.llm import create_qwen_llm
from agent.retrieval import default_retrieval_adapters
from agent.schemas import (
    DecisionLog,
    EvidenceGraph,
    EvidenceSearchPlan,
    ExperimentPlanBatch,
    HaltedRun,
    HypothesisBatch,
    HypothesisCandidate,
    IssueCode,
    ReviewBatch,
    ReviewIssue,
    ScientificResearchPlan,
    TaskBudget,
    TaskEnvelope,
)
from agent.services.datasets import ground_dataset_specs
from agent.services.scientific_checks import run_scientific_check
from agent.state import HypothesisInput, HypothesisPipelineState

MAX_RETRIEVAL_QUERIES = 3
MAX_RETRIEVAL_RESULTS_PER_QUERY = 8
MAX_CURATOR_MODEL_CALLS = 1
MAX_REVISIONS = 2

_EVIDENCE_ISSUES = {
    IssueCode.INVALID_REFERENCE,
    IssueCode.MISSING_EVIDENCE_LOCATOR,
}
_CANDIDATE_ISSUES = {
    IssueCode.UNSUPPORTED_CLAIM,
    IssueCode.CONTRADICTED,
    IssueCode.NOT_FALSIFIABLE,
    IssueCode.OFF_TOPIC,
}
_METHOD_ISSUES = {
    IssueCode.DATA_UNAVAILABLE,
    IssueCode.METHOD_MISMATCH,
    IssueCode.INSUFFICIENT_BASELINE,
    IssueCode.MISSING_FEASIBILITY_RESULT,
}


class RetrievalAdapter(Protocol):
    """Retrieval boundary available only to the evidence curator."""

    async def retrieve(self, query: str, max_results: int) -> EvidenceGraph: ...


class KernelComponents(Protocol):
    """Bounded artifact-producing components used by graph nodes."""

    async def curate_evidence(
        self, brief: Any, issues: list[Any] | None = None
    ) -> EvidenceGraph: ...

    async def discover_patterns(
        self, evidence: EvidenceGraph, brief: Any
    ) -> HypothesisBatch: ...

    async def reason_mechanisms(
        self, evidence: EvidenceGraph, brief: Any
    ) -> HypothesisBatch: ...

    async def design_methods(
        self,
        evidence: EvidenceGraph,
        candidates: list[HypothesisCandidate],
        issues: list[Any] | None = None,
    ) -> ExperimentPlanBatch: ...

    async def revise_candidates(
        self,
        evidence: EvidenceGraph,
        candidates: list[HypothesisCandidate],
        issues: list[Any],
        brief: Any,
    ) -> HypothesisBatch: ...

    async def review(
        self,
        evidence: EvidenceGraph,
        candidates: list[HypothesisCandidate],
        plans: list[Any],
    ) -> ReviewBatch: ...


@dataclass
class StructuredKernelComponents:
    """Qwen structured-output components with explicit retrieval budgets."""

    llm: Any | None = None
    retrieval_adapters: dict[str, RetrievalAdapter] | None = None

    def __post_init__(self) -> None:
        unknown = set(self.retrieval_adapters or {}) - {"local_rag", "arxiv"}
        if unknown:
            raise ValueError(f"unsupported retrieval adapters: {sorted(unknown)}")

    def _llm(self) -> Any:
        if self.llm is None:
            self.llm = create_qwen_llm(
                temperature=0.0,
                prompt_version="hypothesis-kernel-v1",
                schema_version="scientific-v1",
            )
        return self.llm

    async def _invoke(
        self,
        schema: type,
        role: str,
        instruction: str,
        payload: Any,
        *,
        allowed_tools: list[str] | None = None,
        max_tool_calls: int = 0,
        acceptance_criteria: list[str],
    ) -> Any:
        envelope = TaskEnvelope(
            task_id=f"{role}-v1",
            agent_role=role,
            allowed_tools=allowed_tools or [],
            budget=TaskBudget(
                max_model_calls=MAX_CURATOR_MODEL_CALLS,
                max_tool_calls=max_tool_calls,
            ),
            acceptance_criteria=acceptance_criteria,
        )
        model = self._llm().with_structured_output(schema)
        return await model.ainvoke(
            [
                SystemMessage(content=instruction),
                HumanMessage(
                    content=json.dumps(
                        {
                            "task_envelope": envelope.model_dump(mode="json"),
                            "artifact_input": payload,
                        },
                        ensure_ascii=False,
                        sort_keys=True,
                    )
                ),
            ]
        )

    async def curate_evidence(
        self, brief: Any, issues: list[Any] | None = None
    ) -> EvidenceGraph:
        if brief.evidence_pack_id:
            return await resolve_evidence_pack(brief.evidence_pack_id, brief)
        if brief.seed_queries and not issues:
            queries = brief.seed_queries[:MAX_RETRIEVAL_QUERIES]
        else:
            search_plan = await self._invoke(
                EvidenceSearchPlan,
                "evidence_curator",
                "Plan a small set of distinct literature queries for the supplied "
                "research brief. If review issues are present, target only the "
                "missing evidence. Do not claim that any result exists.",
                {
                    "brief": brief.model_dump(mode="json"),
                    "review_issues": [
                        issue.model_dump(mode="json") for issue in issues or []
                    ],
                },
                allowed_tools=sorted((self.retrieval_adapters or {}).keys()),
                max_tool_calls=MAX_RETRIEVAL_QUERIES
                * len(self.retrieval_adapters or {}),
                acceptance_criteria=[
                    "Return at most three non-duplicate queries",
                    "Queries must address the research question or review issues",
                ],
            )
            queries = search_plan.queries[:MAX_RETRIEVAL_QUERIES]

        retrieved: list[EvidenceGraph] = []
        retrieval_errors: list[str] = []
        for query in queries:
            for name, adapter in (self.retrieval_adapters or {}).items():
                try:
                    retrieved.append(
                        await adapter.retrieve(query, MAX_RETRIEVAL_RESULTS_PER_QUERY)
                    )
                except Exception as exc:
                    retrieval_errors.append(f"{name}: {type(exc).__name__}")
        combined = _merge_evidence(retrieved, brief.max_sources)
        if not combined.sources and retrieval_errors:
            raise RuntimeError(
                "all evidence retrieval failed: " + ", ".join(retrieval_errors)
            )
        return combined

    async def discover_patterns(
        self, evidence: EvidenceGraph, brief: Any
    ) -> HypothesisBatch:
        return await self._invoke(
            HypothesisBatch,
            "pattern_discovery",
            "Independently identify inductive patterns using only the supplied "
            "EvidenceGraph. The research brief is binding: reject evidence that "
            "does not address its question and keep every candidate on-topic. "
            "Generate a constructive causal or intervention hypothesis, not a "
            "claim about missing evidence, source scope, or logical entailment. "
            "Every premise id must refer to supplied evidence.",
            {
                "brief": brief.model_dump(mode="json"),
                "evidence": evidence.model_dump(mode="json"),
            },
            acceptance_criteria=[
                "Use only supplied evidence fact IDs",
                "Provide falsifiable predictions",
                "Every candidate must directly answer the research question",
                "Do not propose literature-audit or meta-evidence claims",
            ],
        )

    async def reason_mechanisms(
        self, evidence: EvidenceGraph, brief: Any
    ) -> HypothesisBatch:
        return await self._invoke(
            HypothesisBatch,
            "mechanism_reasoning",
            "Independently derive testable mechanisms using only the supplied "
            "EvidenceGraph. The research brief is binding: reject evidence that "
            "does not address its question and keep every candidate on-topic. "
            "Generate a constructive causal or intervention mechanism, not a "
            "claim about missing evidence, source scope, or logical entailment. "
            "Every premise id must refer to supplied evidence.",
            {
                "brief": brief.model_dump(mode="json"),
                "evidence": evidence.model_dump(mode="json"),
            },
            acceptance_criteria=[
                "Use only supplied evidence fact IDs",
                "Provide explicit derivation steps",
                "Every candidate must directly answer the research question",
                "Do not propose literature-audit or meta-evidence claims",
            ],
        )

    async def design_methods(
        self,
        evidence: EvidenceGraph,
        candidates: list[HypothesisCandidate],
        issues: list[Any] | None = None,
    ) -> ExperimentPlanBatch:
        batch = await self._invoke(
            ExperimentPlanBatch,
            "method_designer",
            "Design methods only for the supplied candidates and evidence. Dataset "
            "verification must remain false unless verified metadata is supplied. "
            "Name public source datasets with exact Hugging Face org/name IDs. "
            "Include one to three deterministic scientific_checks using only: "
            "proportion_sample_size, mean_sample_size, confidence_interval, "
            "cohen_d, or resource_calculation. Supply request inputs only; all "
            "standard deviations, margins, sample sizes, durations, and worker "
            "counts must be strictly positive.",
            {
                "evidence": evidence.model_dump(mode="json"),
                "candidates": [item.model_dump(mode="json") for item in candidates],
                "review_issues": [item.model_dump(mode="json") for item in issues or []],
            },
            acceptance_criteria=[
                "Match every hypothesis ID",
                "Include baselines, metrics, and statistical tests",
                "Do not fabricate dataset verification",
                "Include an executable numeric feasibility check",
                "Scientific check inputs must satisfy their numeric domains",
            ],
        )
        grounded_plans = []
        for plan in batch.plans:
            datasets = await ground_dataset_specs(plan.datasets, evidence)
            grounded_plans.append(plan.model_copy(update={"datasets": datasets}))
        return ExperimentPlanBatch(plans=grounded_plans)

    async def revise_candidates(
        self,
        evidence: EvidenceGraph,
        candidates: list[HypothesisCandidate],
        issues: list[Any],
        brief: Any,
    ) -> HypothesisBatch:
        return await self._invoke(
            HypothesisBatch,
            "candidate_reviser",
            "Revise only the cited candidate issues using only supplied evidence. "
            "The research brief is binding and every revised candidate must "
            "directly answer it as a constructive causal or intervention "
            "hypothesis, never as a claim about missing evidence, source scope, "
            "or logical entailment. Keep stable hypothesis ids.",
            {
                "brief": brief.model_dump(mode="json"),
                "evidence": evidence.model_dump(mode="json"),
                "candidates": [item.model_dump(mode="json") for item in candidates],
                "issues": [item.model_dump(mode="json") for item in issues],
            },
            acceptance_criteria=[
                "Keep stable hypothesis IDs",
                "Resolve coded candidate issues only",
                "Use only supplied evidence",
            ],
        )

    async def review(
        self,
        evidence: EvidenceGraph,
        candidates: list[HypothesisCandidate],
        plans: list[Any],
    ) -> ReviewBatch:
        return await self._invoke(
            ReviewBatch,
            "falsification_reviewer",
            "Act as an independent falsification reviewer. Emit only coded "
            "ReviewIssue objects; use severity error for required rework. "
            "Use INVALID_REFERENCE only when bibliographic identity or source "
            "verification is invalid, and target the SourceRecord source_id, "
            "never a hypothesis_id. Use UNSUPPORTED_CLAIM when a conclusion "
            "overstates its cited facts, CONTRADICTED when evidence states the "
            "opposite, NOT_FALSIFIABLE for predictions without a refutation test, "
            "DATA_UNAVAILABLE for unavailable source data, and METHOD_MISMATCH "
            "or INSUFFICIENT_BASELINE only for experiment-design defects.",
            {
                "evidence": evidence.model_dump(mode="json"),
                "candidates": [item.model_dump(mode="json") for item in candidates],
                "experiment_plans": [item.model_dump(mode="json") for item in plans],
            },
            acceptance_criteria=[
                "Emit coded ReviewIssue artifacts only",
                "Identify falsification and method failures independently",
            ],
        )


def determine_rework_route(issue_codes: list[IssueCode]) -> str:
    """Map issue codes to one deterministic targeted rework route."""
    codes = set(issue_codes)
    if codes & _EVIDENCE_ISSUES:
        return "evidence_rework"
    if codes & _CANDIDATE_ISSUES:
        return "candidate_rework"
    if codes & _METHOD_ISSUES:
        return "method_rework"
    return "finalize"


def artifact_hash(state: HypothesisPipelineState) -> str:
    """Hash reviewable artifacts canonically for stall detection."""
    payload = {
        "evidence_graph": _dump(state.get("evidence_graph")),
        "candidates": _dump(state.get("candidates", [])),
        "experiment_plans": _dump(state.get("experiment_plans", [])),
    }
    encoded = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def controller_update(state: HypothesisPipelineState) -> dict[str, Any]:
    """Validate reviewer output and enforce bounded, non-stalling revisions."""
    digest = artifact_hash(state)
    iteration = state.get("iteration", 0)
    errors = [
        issue
        for issue in state.get("review_issues", [])
        if issue.severity == "error" and not issue.resolved
    ]
    reason_codes = [issue.code.value for issue in errors]
    candidates = state.get("candidates", [])
    planned_ids = {plan.hypothesis_id for plan in state.get("experiment_plans", [])}

    def affects_candidate(issue: ReviewIssue, hypothesis_id: str) -> bool:
        return issue.artifact_id == hypothesis_id or issue.artifact_id.startswith(
            f"{hypothesis_id}:"
        )

    global_errors = [
        issue
        for issue in errors
        if not any(
            affects_candidate(issue, candidate.hypothesis_id)
            for candidate in candidates
        )
    ]
    clean_ids = {
        candidate.hypothesis_id
        for candidate in candidates
        if candidate.hypothesis_id in planned_ids
        and not any(
            affects_candidate(issue, candidate.hypothesis_id)
            for issue in errors
        )
    }
    partial_acceptance = bool(errors and clean_ids and not global_errors)

    if not errors or partial_acceptance:
        route = "accepted"
        if partial_acceptance:
            reason_codes.append("PARTIAL_ACCEPTANCE")
    elif state.get("previous_artifact_hash") == digest:
        route = "halt_stalled"
        reason_codes.append("STALLED_ARTIFACT_HASH")
    elif iteration >= MAX_REVISIONS:
        route = "halt_exhausted"
        reason_codes.append("MAX_REVISIONS")
    else:
        route = determine_rework_route([issue.code for issue in errors])

    next_iteration = iteration + (1 if route.endswith("_rework") else 0)
    decision = DecisionLog(
        iteration=iteration,
        route=route,
        reason_codes=reason_codes,
        input_hash=digest,
    )
    update: dict[str, Any] = {
        "route": route,
        "current_artifact_hash": digest,
        "iteration": next_iteration,
        "decisions": [*state.get("decisions", []), decision],
    }
    if route == "accepted":
        update["status"] = "accepted"
        accepted_ids = clean_ids or {candidate.hypothesis_id for candidate in candidates}
        update["candidates"] = [
            candidate.model_copy(
                update={
                    "status": (
                        "accepted"
                        if candidate.hypothesis_id in accepted_ids
                        else "rejected"
                    )
                }
            )
            for candidate in candidates
        ]
        if partial_acceptance:
            update["review_issues"] = [
                issue.model_copy(
                    update={
                        "resolved": issue.resolved or any(
                            affects_candidate(issue, candidate.hypothesis_id)
                            and candidate.hypothesis_id not in accepted_ids
                            for candidate in candidates
                        )
                    }
                )
                for issue in state.get("review_issues", [])
            ]
    elif route.startswith("halt_"):
        update["status"] = "halted"
        update["error"] = (
            "Unresolved review errors stalled without artifact changes."
            if route == "halt_stalled"
            else "Unresolved review errors exceeded the revision limit."
        )
    if route.endswith("_rework"):
        update["previous_artifact_hash"] = digest
    return update


def compile_report(state: HypothesisPipelineState) -> ScientificResearchPlan:
    """Compile a final report deterministically without a report-writing agent."""
    candidates = sorted(
        state.get("candidates", []), key=lambda item: item.hypothesis_id
    )
    if not candidates:
        raise ValueError("cannot compile a report without a hypothesis candidate")
    candidate = next(
        (item for item in candidates if item.status == "accepted"), candidates[0]
    )
    plans = sorted(
        state.get("experiment_plans", []), key=lambda item: item.hypothesis_id
    )
    plan = next(
        (item for item in plans if item.hypothesis_id == candidate.hypothesis_id),
        None,
    )
    if plan is None:
        raise ValueError("cannot compile a report without a matching experiment plan")
    evidence = state["evidence_graph"]
    references = [
        {
            "reference_id": source.source_id,
            "title": source.title,
            "authors": source.authors,
            "year": source.year,
            "url": source.url,
            "arxiv_id": source.identifier if source.source_type == "arxiv" else None,
            "verified": True,
        }
        for source in sorted(evidence.sources, key=lambda item: item.source_id)
        if source.verified and source.url and source.source_type != "dataset"
    ]
    return ScientificResearchPlan(
        problem_statement=state["brief"].question,
        rationale=candidate.derivation_steps,
        technical_details=plan.technical_details,
        datasets=plan.datasets,
        paper_title=candidate.title,
        paper_abstract=(
            f"{candidate.statement} Prediction: {candidate.prediction} "
            f"Evaluation: {plan.expected_results}"
        ),
        methods=plan.methods,
        experiments=plan,
        results=[
            result
            for result in state.get("validation_results", [])
            if result.hypothesis_id in {None, candidate.hypothesis_id}
        ],
        references=references,
    )


def build_hypothesis_graph(
    llm: Any | None = None,
    retrieval_adapters: dict[str, RetrievalAdapter] | None = None,
    *,
    components: KernelComponents | None = None,
    artifact_root: Path | None = None,
):
    """Build an injectable, network-free-at-construction hypothesis graph."""
    adapters = (
        retrieval_adapters
        if retrieval_adapters is not None
        else default_retrieval_adapters()
    )
    kernel = components or StructuredKernelComponents(llm, adapters)

    def save(state: HypothesisPipelineState, name: str, value: Any) -> None:
        ArtifactStore(state["run_id"], artifact_root).write(name, value)

    async def initialize(state: HypothesisPipelineState) -> dict[str, Any]:
        run_id = state.get("run_id") or uuid.uuid4().hex
        update = {
            "run_id": run_id,
            "iteration": 0,
            "decisions": [],
            "status": "running",
        }
        ArtifactStore(run_id, artifact_root).write("brief", state["brief"])
        return update

    async def curate(state: HypothesisPipelineState) -> dict[str, Any]:
        evidence = await kernel.curate_evidence(
            state["brief"], state.get("review_issues")
        )
        save(state, "evidence_graph", evidence)
        return {"evidence_graph": evidence}

    async def pattern(state: HypothesisPipelineState) -> dict[str, Any]:
        batch = await kernel.discover_patterns(
            state["evidence_graph"], state["brief"]
        )
        save(state, "pattern_candidates", batch)
        return {"candidates": batch.candidates}

    async def mechanism(state: HypothesisPipelineState) -> dict[str, Any]:
        batch = await kernel.reason_mechanisms(
            state["evidence_graph"], state["brief"]
        )
        save(state, "mechanism_candidates", batch)
        return {"candidates": batch.candidates}

    async def methods(state: HypothesisPipelineState) -> dict[str, Any]:
        batch = await kernel.design_methods(
            state["evidence_graph"],
            state.get("candidates", []),
            state.get("review_issues"),
        )
        save(state, "experiment_plans", batch)
        return {"experiment_plans": batch.plans}

    async def scientific_checks(state: HypothesisPipelineState) -> dict[str, Any]:
        results = []
        issues = []
        for plan in state.get("experiment_plans", []):
            for index, request in enumerate(plan.scientific_checks):
                try:
                    result = run_scientific_check(request)
                    results.append(
                        result.model_copy(
                            update={"hypothesis_id": plan.hypothesis_id}
                        )
                    )
                except Exception as exc:
                    identity = f"{plan.hypothesis_id}\0{index}\0{type(exc).__name__}"
                    suffix = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:12]
                    issues.append(
                        ReviewIssue(
                            issue_id=f"scientific-check-{suffix}",
                            code=IssueCode.METHOD_MISMATCH,
                            severity="error",
                            artifact_id=plan.hypothesis_id,
                            message=(
                                "Scientific check request is invalid: "
                                f"{type(exc).__name__}"
                            ),
                            required_action=(
                                "Use a supported check with valid numeric inputs."
                            ),
                        )
                    )
        save(state, f"scientific_checks_{state.get('iteration', 0)}", results)
        return {
            "validation_results": results,
            "scientific_check_issues": issues,
        }

    async def review(state: HypothesisPipelineState) -> dict[str, Any]:
        batch = await kernel.review(
            state["evidence_graph"],
            state.get("candidates", []),
            state.get("experiment_plans", []),
        )
        save(state, f"review_{state.get('iteration', 0)}", batch)
        return {
            "review_issues": merge_review_issues(
                batch.issues,
                state.get("scientific_check_issues", []),
            )
        }

    async def validate(state: HypothesisPipelineState) -> dict[str, Any]:
        deterministic = validate_artifacts(state)
        model_issues = normalize_model_review_issues(
            state["evidence_graph"],
            state.get("review_issues", []),
            state.get("experiment_plans", []),
        )
        issues = merge_review_issues(
            model_issues, deterministic
        )
        save(state, f"validation_{state.get('iteration', 0)}", issues)
        return {"review_issues": issues}

    async def control(state: HypothesisPipelineState) -> dict[str, Any]:
        update = controller_update(state)
        save(state, f"decision_{len(update['decisions'])}", update["decisions"][-1])
        return update

    async def revise_candidates(state: HypothesisPipelineState) -> dict[str, Any]:
        batch = await kernel.revise_candidates(
            state["evidence_graph"],
            state.get("candidates", []),
            state.get("review_issues", []),
            state["brief"],
        )
        save(state, f"candidate_revision_{state['iteration']}", batch)
        return {"candidates": batch.candidates}

    async def rework_evidence(state: HypothesisPipelineState) -> dict[str, Any]:
        update = await curate(state)
        return {
            **update,
            "candidates": Overwrite(value=[]),
            "experiment_plans": [],
        }

    async def finalize(state: HypothesisPipelineState) -> dict[str, Any]:
        report = compile_report(state)
        save(state, "final_plan", report)
        return {"final_plan": report}

    async def halt(state: HypothesisPipelineState) -> dict[str, Any]:
        unresolved = [
            issue
            for issue in state.get("review_issues", [])
            if issue.severity == "error" and not issue.resolved
        ]
        artifact = HaltedRun(
            run_id=state["run_id"],
            reason=(
                "stalled"
                if state["route"] == "halt_stalled"
                else "revision_limit"
            ),
            unresolved_issues=unresolved,
        )
        save(state, "halted", artifact)
        return {"halted": artifact}

    def fan_out(state: HypothesisPipelineState) -> list[Send]:
        scoped = {
            "run_id": state["run_id"],
            "brief": state["brief"],
            "evidence_graph": state["evidence_graph"],
        }
        return [
            Send("pattern_discovery", scoped),
            Send("mechanism_reasoning", scoped),
        ]

    def route(state: HypothesisPipelineState) -> str:
        return state["route"]

    builder = StateGraph(HypothesisPipelineState, input_schema=HypothesisInput)
    builder.add_node("initialize", initialize)
    builder.add_node("evidence_curator", curate)
    builder.add_node("proposal_fanout", lambda _state: {})
    builder.add_node("pattern_discovery", pattern)
    builder.add_node("mechanism_reasoning", mechanism)
    builder.add_node("method_designer", methods)
    builder.add_node("scientific_validator", scientific_checks)
    builder.add_node("falsification_reviewer", review)
    builder.add_node("artifact_validator", validate)
    builder.add_node("controller", control)
    builder.add_node("evidence_rework", rework_evidence)
    builder.add_node("candidate_rework", revise_candidates)
    builder.add_node("method_rework", methods)
    builder.add_node("report_compiler", finalize)
    builder.add_node("halted_run", halt)

    builder.add_edge(START, "initialize")
    builder.add_edge("initialize", "evidence_curator")
    builder.add_edge("evidence_curator", "proposal_fanout")
    builder.add_conditional_edges("proposal_fanout", fan_out)
    builder.add_edge(
        ["pattern_discovery", "mechanism_reasoning"], "method_designer"
    )
    builder.add_edge("method_designer", "scientific_validator")
    builder.add_edge("scientific_validator", "falsification_reviewer")
    builder.add_edge("falsification_reviewer", "artifact_validator")
    builder.add_edge("artifact_validator", "controller")
    builder.add_conditional_edges(
        "controller",
        route,
        {
            "evidence_rework": "evidence_rework",
            "candidate_rework": "candidate_rework",
            "method_rework": "method_rework",
            "accepted": "report_compiler",
            "halt_stalled": "halted_run",
            "halt_exhausted": "halted_run",
        },
    )
    builder.add_edge("evidence_rework", "proposal_fanout")
    builder.add_edge("candidate_rework", "method_designer")
    builder.add_edge("method_rework", "scientific_validator")
    builder.add_edge("report_compiler", END)
    builder.add_edge("halted_run", END)
    return builder.compile(name="hypothesis")


def _merge_evidence(graphs: list[EvidenceGraph], max_sources: int) -> EvidenceGraph:
    all_sources = {}
    all_facts = {}
    relations = {}
    for graph in graphs:
        for source in graph.sources:
            all_sources[source.source_id] = source
        for fact in graph.facts:
            all_facts[fact.fact_id] = fact
        for relation in graph.relations:
            key = (relation.source_fact_id, relation.target_fact_id, relation.relation)
            relations[key] = relation
    ranked_sources = sorted(
        all_sources.values(),
        key=lambda source: (
            -float(source.metadata.get("relevance_score", 0.0)),
            source.source_id,
        ),
    )
    selected = []
    selected_ids: set[str] = set()
    selected_types: set[str] = set()
    for source in ranked_sources:
        if source.source_type not in selected_types and len(selected) < max_sources:
            selected.append(source)
            selected_ids.add(source.source_id)
            selected_types.add(source.source_type)
    for source in ranked_sources:
        if len(selected) >= max_sources:
            break
        if source.source_id not in selected_ids:
            selected.append(source)
            selected_ids.add(source.source_id)
    facts = {
        fact_id: fact
        for fact_id, fact in all_facts.items()
        if fact.source_id in selected_ids
    }
    valid_relations = [
        relation
        for relation in relations.values()
        if relation.source_fact_id in facts and relation.target_fact_id in facts
    ]
    return EvidenceGraph(
        sources=selected,
        facts=list(facts.values()),
        relations=valid_relations,
    )


def _dump(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    if isinstance(value, list):
        return [_dump(item) for item in value]
    return value


graph = build_hypothesis_graph()
