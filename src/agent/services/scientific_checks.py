"""Typed deterministic scientific calculations with no code execution."""

from __future__ import annotations

import math
from statistics import NormalDist

from pydantic import TypeAdapter

from agent.schemas import (
    CohenDEffectSizeCheck,
    ConfidenceIntervalCheck,
    MeanSampleSizeCheck,
    ProportionSampleSizeCheck,
    ResourceCalculationCheck,
    ScientificCheckRequest,
    StrictModel,
    ValidationResult,
)

_CHECK_ADAPTER = TypeAdapter(ScientificCheckRequest)


def run_scientific_check(
    request: ScientificCheckRequest | dict,
) -> ValidationResult:
    """Validate and dispatch one whitelisted deterministic calculation."""
    check = _CHECK_ADAPTER.validate_python(request)
    _validate_numeric_ranges(check)
    if isinstance(check, ProportionSampleSizeCheck):
        z = _z(check.confidence)
        size = math.ceil(
            z**2 * check.proportion * (1 - check.proportion) / check.margin_error**2
        )
        return _result(check, "z^2*p*(1-p)/e^2", {"sample_size": size})
    if isinstance(check, MeanSampleSizeCheck):
        z = _z(check.confidence)
        size = math.ceil((z * check.standard_deviation / check.margin_error) ** 2)
        return _result(check, "(z*sigma/e)^2", {"sample_size": size})
    if isinstance(check, ConfidenceIntervalCheck):
        z = _z(check.confidence)
        if check.statistic == "proportion":
            if not 0 <= check.estimate <= 1:
                raise ValueError("a proportion estimate must be between 0 and 1")
            standard_error = math.sqrt(
                check.estimate * (1 - check.estimate) / check.sample_size
            )
            formula = "p +/- z*sqrt(p*(1-p)/n)"
        else:
            if check.standard_deviation is None:
                raise ValueError("mean confidence intervals require standard_deviation")
            standard_error = check.standard_deviation / math.sqrt(check.sample_size)
            formula = "mean +/- z*s/sqrt(n)"
        delta = z * standard_error
        return _result(
            check,
            formula,
            {
                "lower": check.estimate - delta,
                "upper": check.estimate + delta,
                "standard_error": standard_error,
            },
        )
    if isinstance(check, CohenDEffectSizeCheck):
        pooled = math.sqrt(
            (check.standard_deviation_a**2 + check.standard_deviation_b**2) / 2
        )
        return _result(
            check,
            "(mean_a-mean_b)/sqrt((sd_a^2+sd_b^2)/2)",
            {"cohen_d": (check.mean_a - check.mean_b) / pooled},
        )
    total_seconds = check.items * check.seconds_per_item / check.workers
    return _result(
        check,
        "items*seconds_per_item/workers",
        {"wall_seconds": total_seconds, "wall_hours": total_seconds / 3600},
    )


def _validate_numeric_ranges(check: StrictModel) -> None:
    confidence = getattr(check, "confidence", None)
    if confidence is not None and not 0 < confidence < 1:
        raise ValueError("confidence must be between zero and one")
    if isinstance(check, ProportionSampleSizeCheck):
        if not 0 <= check.proportion <= 1:
            raise ValueError("proportion must be between zero and one")
        if not 0 < check.margin_error < 1:
            raise ValueError("margin_error must be between zero and one")
    elif isinstance(check, MeanSampleSizeCheck):
        if check.standard_deviation <= 0 or check.margin_error <= 0:
            raise ValueError("standard deviation and margin error must be positive")
    elif isinstance(check, ConfidenceIntervalCheck):
        if check.sample_size < 2:
            raise ValueError("sample_size must be at least two")
        if (
            check.statistic == "mean"
            and (check.standard_deviation is None or check.standard_deviation <= 0)
        ):
            raise ValueError("mean confidence intervals require positive deviation")
    elif isinstance(check, CohenDEffectSizeCheck):
        if check.standard_deviation_a <= 0 or check.standard_deviation_b <= 0:
            raise ValueError("standard deviations must be positive")
    elif isinstance(check, ResourceCalculationCheck):
        if check.items < 1 or check.seconds_per_item <= 0 or check.workers < 1:
            raise ValueError("resource calculation inputs must be positive")


def _z(confidence: float) -> float:
    return NormalDist().inv_cdf(0.5 + confidence / 2)


def _result(
    check: StrictModel,
    formula: str,
    outputs: dict[str, float | int | str],
) -> ValidationResult:
    return ValidationResult(
        check_type=check.check_type,
        mode="derived",
        inputs=check.model_dump(exclude={"check_type"}),
        assumptions=["Normal approximation", "Independent observations"],
        formula=formula,
        outputs=outputs,
    )
