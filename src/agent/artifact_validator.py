"""Deterministic cross-artifact validation for the hypothesis pipeline."""

from __future__ import annotations

import hashlib
import re

from agent.schemas import EvidenceGraph, ExperimentPlan, IssueCode, ReviewIssue
from agent.state import HypothesisPipelineState

_STOP_WORDS = {
    "a",
    "an",
    "and",
    "are",
    "can",
    "does",
    "for",
    "from",
    "how",
    "in",
    "is",
    "of",
    "on",
    "or",
    "the",
    "to",
    "with",
}
_MIN_BRIEF_TERM_COVERAGE = 0.2


def validate_artifacts(state: HypothesisPipelineState) -> list[ReviewIssue]:
    """Return stable coded issues for cross-artifact integrity failures."""
    evidence = state["evidence_graph"]
    fact_ids = {fact.fact_id for fact in evidence.facts}
    facts_by_id = {fact.fact_id: fact for fact in evidence.facts}
    sources = {source.source_id: source for source in evidence.sources}
    plans = {
        plan.hypothesis_id: plan for plan in state.get("experiment_plans", [])
    }
    issues: list[ReviewIssue] = []

    for source in sorted(evidence.sources, key=lambda item: item.source_id):
        if _invalid_source(source):
            issues.append(
                _issue(
                    IssueCode.INVALID_REFERENCE,
                    source.source_id,
                    "Evidence source is unverified or lacks required identifiers.",
                    "Verify or replace the evidence source before use.",
                )
            )

    for fact in sorted(evidence.facts, key=lambda item: item.fact_id):
        source = sources.get(fact.source_id)
        if source and source.source_type == "local_pdf" and fact.page is None:
            issues.append(
                _issue(
                    IssueCode.MISSING_EVIDENCE_LOCATOR,
                    fact.fact_id,
                    "Local PDF evidence lacks a page locator.",
                    "Re-index the PDF with page-aware chunks before using this fact.",
                )
            )

    brief = state.get("brief")
    for candidate in sorted(
        state.get("candidates", []), key=lambda item: item.hypothesis_id
    ):
        if brief is not None and _brief_term_coverage(brief, candidate) < (
            _MIN_BRIEF_TERM_COVERAGE
        ):
            issues.append(
                _issue(
                    IssueCode.OFF_TOPIC,
                    candidate.hypothesis_id,
                    "Candidate does not cover enough terms from the research brief.",
                    "Revise the candidate to answer the supplied research question directly.",
                )
            )
        referenced = set(candidate.supporting_fact_ids) | set(
            candidate.conflicting_fact_ids
        )
        missing = sorted(referenced - fact_ids)
        if missing:
            issues.append(
                _issue(
                    IssueCode.UNSUPPORTED_CLAIM,
                    candidate.hypothesis_id,
                    f"Candidate references missing fact IDs: {', '.join(missing)}",
                    "Regenerate the candidate using only existing evidence fact IDs.",
                )
            )

        available_premises = set(fact_ids)
        invalid_premises: list[str] = []
        for step in candidate.derivation_steps:
            invalid_premises.extend(
                premise
                for premise in step.premise_ids
                if premise not in available_premises
            )
            available_premises.add(step.step_id)
        if invalid_premises:
            issues.append(
                _issue(
                    IssueCode.UNSUPPORTED_CLAIM,
                    f"{candidate.hypothesis_id}:derivation",
                    "Derivation references missing or forward premise IDs: "
                    + ", ".join(sorted(set(invalid_premises))),
                    "Rebuild derivation steps from evidence facts or earlier steps.",
                )
            )

        invalid_sources = sorted(
            {
                fact.source_id
                for fact_id in referenced & fact_ids
                for fact in [facts_by_id[fact_id]]
                if _invalid_source(sources.get(fact.source_id))
            }
        )
        if invalid_sources:
            issues.append(
                _issue(
                    IssueCode.INVALID_REFERENCE,
                    candidate.hypothesis_id,
                    "Candidate relies on invalid or unverified sources: "
                    + ", ".join(invalid_sources),
                    "Replace or verify the cited evidence sources.",
                )
            )

        plan = plans.get(candidate.hypothesis_id)
        if plan is None:
            issues.append(
                _issue(
                    IssueCode.METHOD_MISMATCH,
                    candidate.hypothesis_id,
                    "No experiment plan matches this hypothesis.",
                    "Create an experiment plan with the same hypothesis_id.",
                )
            )
            continue

        missing_design = [
            name
            for name, values in (
                ("baselines", plan.baselines),
                ("metrics", plan.metrics),
                ("statistical_tests", plan.statistical_tests),
            )
            if not values
        ]
        if missing_design:
            issues.append(
                _issue(
                    IssueCode.INSUFFICIENT_BASELINE,
                    candidate.hypothesis_id,
                    "Experiment plan lacks: " + ", ".join(missing_design),
                    "Add at least one baseline, metric, and statistical test.",
                )
            )

        if not getattr(plan, "scientific_checks", []):
            issues.append(
                _issue(
                    IssueCode.MISSING_FEASIBILITY_RESULT,
                    candidate.hypothesis_id,
                    "Experiment plan has no executable deterministic feasibility check.",
                    "Add one supported scientific check with explicit numeric inputs.",
                )
            )

        unverified_datasets = sorted(
            dataset.name
            for dataset in plan.datasets
            if dataset.role == "source" and not dataset.verified
        )
        if unverified_datasets:
            issues.append(
                _issue(
                    IssueCode.DATA_UNAVAILABLE,
                    candidate.hypothesis_id,
                    "Experiment plan uses unverified datasets: "
                    + ", ".join(unverified_datasets),
                    "Resolve dataset metadata before accepting the experiment plan.",
                )
            )

    return _deduplicate(issues)


def normalize_model_review_issues(
    evidence: EvidenceGraph,
    model_issues: list[ReviewIssue],
    experiment_plans: list[ExperimentPlan] | None = None,
) -> list[ReviewIssue]:
    """Restrict model bibliographic findings to actual source artifacts."""
    source_ids = {source.source_id for source in evidence.sources}
    verified_dataset_plans = {
        plan.hypothesis_id
        for plan in experiment_plans or []
        if all(
            dataset.role != "source" or dataset.verified
            for dataset in plan.datasets
        )
    }
    normalized: list[ReviewIssue] = []
    for issue in model_issues:
        if (
            issue.code == IssueCode.DATA_UNAVAILABLE
            and issue.artifact_id in verified_dataset_plans
        ):
            continue
        if (
            issue.code == IssueCode.INVALID_REFERENCE
            and issue.artifact_id not in source_ids
        ):
            message = issue.message.casefold()
            if any(
                marker in message
                for marker in ("arxiv", "doi", "identifier", "url", "bibliograph")
            ):
                continue
            issue = issue.model_copy(update={"code": IssueCode.UNSUPPORTED_CLAIM})
        normalized.append(issue)
    return normalized


def merge_review_issues(
    model_issues: list[ReviewIssue],
    validator_issues: list[ReviewIssue],
) -> list[ReviewIssue]:
    """Merge issues deterministically, preferring validator findings."""
    merged: dict[tuple[IssueCode, str], ReviewIssue] = {}
    for issue in [*validator_issues, *model_issues]:
        merged.setdefault((issue.code, issue.artifact_id), issue)
    return sorted(
        merged.values(),
        key=lambda issue: (issue.code.value, issue.artifact_id, issue.issue_id),
    )


def _invalid_source(source) -> bool:
    if source is None or not source.verified:
        return True
    return source.source_type == "arxiv" and not (source.identifier and source.url)


def _brief_term_coverage(brief, candidate) -> float:
    brief_text = " ".join(
        [brief.question, *brief.seed_queries, brief.domain, *brief.constraints]
    )
    candidate_text = " ".join(
        [
            candidate.title,
            candidate.statement,
            candidate.prediction,
            candidate.novelty_rationale,
            *candidate.scope_conditions,
        ]
    )
    brief_terms = _terms(brief_text)
    if not brief_terms:
        return 1.0
    return len(brief_terms & _terms(candidate_text)) / len(brief_terms)


def _terms(text: str) -> set[str]:
    latin = {
        token
        for token in re.findall(r"[a-z0-9]+", text.casefold())
        if len(token) > 1 and token not in _STOP_WORDS
    }
    cjk_sequences = re.findall(r"[\u4e00-\u9fff]+", text)
    cjk_bigrams = {
        sequence[index : index + 2]
        for sequence in cjk_sequences
        for index in range(max(0, len(sequence) - 1))
    }
    return latin | cjk_bigrams


def _issue(
    code: IssueCode,
    artifact_id: str,
    message: str,
    action: str,
) -> ReviewIssue:
    identity = f"{code.value}\0{artifact_id}\0{message}"
    suffix = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:12]
    return ReviewIssue(
        issue_id=f"validator-{suffix}",
        code=code,
        severity="error",
        artifact_id=artifact_id,
        message=message,
        required_action=action,
    )


def _deduplicate(issues: list[ReviewIssue]) -> list[ReviewIssue]:
    return merge_review_issues([], issues)
