"""Fixed-sample and anytime-valid uncertainty intervals for off-policy estimators."""

from __future__ import annotations

import math
from typing import NamedTuple

from coleman.evaluation.off_policy.contracts import (
    EstimatorKind,
    OffPolicyProtocol,
    SupportDiagnostics,
    UncertaintyInterval,
)

_MIN_VARIANCE_SAMPLES = 2


class _SampleStats(NamedTuple):
    """Sample count, unbiased variance and standard error for interval construction."""

    count: int
    variance: float
    se: float


class UncertaintyInput(NamedTuple):
    """Inputs required to build a regime-valid off-policy uncertainty interval."""

    point_estimate: float
    terms: tuple[float, ...]
    diagnostics: SupportDiagnostics
    max_weight_bound: float | None
    raw_weight_sum: float


def _normal_upper_quantile(probability: float) -> float:
    """Approximate standard normal inverse CDF for p in (0.5, 1) using Acklam's method.

    Parameters
    ----------
    probability : float
        Upper-tail cumulative probability strictly inside ``(0.5, 1.0)``.

    Returns
    -------
    float
        Positive standard normal quantile accurate to better than ``1e-9``.
    """
    a = (
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    )
    d = (
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    )
    if probability <= 1.0 - 0.02425:
        q = probability - 0.5
        r = q * q
        num = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q
        den = ((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0
        return num / den
    q = math.sqrt(-2.0 * math.log(1.0 - probability))
    num = ((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]
    den = (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
    return -(num / den)


def max_abs_reward(protocol: OffPolicyProtocol) -> float | None:
    """Return worst-case reward magnitude when both reward bounds are declared.

    Parameters
    ----------
    protocol : OffPolicyProtocol
        Frozen evaluation protocol with optional reward bounds.

    Returns
    -------
    float or None
        ``max(|minimum|, |maximum|)`` when both bounds exist, otherwise ``None``.
    """
    lower = protocol.reward_spec.minimum
    upper = protocol.reward_spec.maximum
    if lower is None or upper is None:
        return None
    return max(abs(lower), abs(upper))


def reward_span(protocol: OffPolicyProtocol) -> float | None:
    """Return full reward range ``maximum - minimum`` when both bounds are declared.

    Parameters
    ----------
    protocol : OffPolicyProtocol
        Frozen evaluation protocol with optional reward bounds.

    Returns
    -------
    float or None
        Strictly positive span when both bounds exist, otherwise ``None``.
    """
    lower = protocol.reward_spec.minimum
    upper = protocol.reward_spec.maximum
    if lower is None or upper is None:
        return None
    return upper - lower


def _term_range(protocol: OffPolicyProtocol, estimator: EstimatorKind, max_weight_bound: float | None) -> float | None:
    """Return conservative range of one per-observation term when bounds are known."""
    lower = protocol.reward_spec.minimum
    upper = protocol.reward_spec.maximum
    if lower is None or upper is None:
        return None
    span = upper - lower
    if estimator == "dm":
        return span
    if max_weight_bound is None:
        return None
    if estimator == "ipw":
        return max(0.0, upper * max_weight_bound) - min(0.0, lower * max_weight_bound)
    return span + 2.0 * max_weight_bound * span


def _propensity_bias_bound(
    protocol: OffPolicyProtocol,
    estimator: EstimatorKind,
    diagnostics: SupportDiagnostics,
    raw_weight_sum: float,
) -> float | None:
    """Return estimator-aware propensity misspecification bias bound when error bound is declared."""
    eps = protocol.lineage.propensity_error_bound
    n_obs = diagnostics.observed_reward_records
    if eps is None or n_obs == 0 or estimator == "dm":
        return None
    factor = eps / (1.0 - eps)
    if estimator == "snips":
        span = reward_span(protocol)
        return factor * span if span is not None else None
    scale = max_abs_reward(protocol) if estimator == "ipw" else reward_span(protocol)
    if scale is None:
        return None
    return factor * (raw_weight_sum / n_obs) * scale


class _BaseInterval(NamedTuple):
    """Nominal radius and validity before clipping and propensity bias widening."""

    radius: float | None
    time_uniform: bool
    valid: bool
    note: str


def _base_radius(
    protocol: OffPolicyProtocol,
    estimator: EstimatorKind,
    stats: _SampleStats,
    max_weight_bound: float | None,
) -> _BaseInterval:
    """Compute nominal half-width before clipping and propensity bias widening."""
    method = protocol.uncertainty_method
    if method == "normal_wald_iid_v1":
        z = _normal_upper_quantile(1.0 - protocol.alpha / 2.0)
        return _BaseInterval(z * stats.se, False, True, "Fixed-sample asymptotic normal Wald interval")
    term_span = _term_range(protocol, estimator, max_weight_bound)
    if method == "empirical_bernstein_fixed_v1":
        if term_span is None:
            return _BaseInterval(
                None, False, False, "Empirical Bernstein requires declared reward bounds and bounded weights"
            )
        log_term = math.log(4.0 / protocol.alpha)
        radius = math.sqrt(2.0 * stats.variance * log_term / stats.count) + (7.0 * term_span * log_term) / (
            3.0 * (stats.count - 1)
        )
        return _BaseInterval(radius, False, True, "Fixed-sample Maurer-Pontil empirical Bernstein interval")
    if term_span is None:
        return _BaseInterval(
            None, True, False, "Anytime martingale confidence sequence requires bounded weighted terms"
        )
    sigma = term_span / 2.0
    log_inner = math.log(math.sqrt(stats.count + 1.0) / protocol.alpha)
    radius = (sigma / stats.count) * math.sqrt(2.0 * (stats.count + 1.0) * log_inner)
    return _BaseInterval(radius, True, True, "Time-uniform normal-mixture martingale confidence sequence")


def _apply_bias_adjustments(
    protocol: OffPolicyProtocol,
    estimator: EstimatorKind,
    inputs: UncertaintyInput,
    base: _BaseInterval,
) -> tuple[float, bool, bool, bool, str]:
    """Fold estimator-aware clipping and propensity error bounds into interval half-width."""
    total_radius = base.radius if base.radius is not None else 0.0
    if estimator == "dm":
        return total_radius, False, False, base.valid, base.note
    valid = base.valid
    note = base.note
    includes_clip = False
    if inputs.diagnostics.clipped_records > 0:
        if inputs.diagnostics.clipping_bias_bound is not None:
            total_radius += inputs.diagnostics.clipping_bias_bound
            includes_clip = True
        else:
            valid = False
            note = "Weight clipping is active without declared reward bounds to bound clipping bias"
    includes_prop = False
    if protocol.lineage.propensity_source == "estimated_propensity":
        prop_bias = _propensity_bias_bound(protocol, estimator, inputs.diagnostics, inputs.raw_weight_sum)
        if prop_bias is not None:
            total_radius += prop_bias
            includes_prop = True
        else:
            note = f"{note}; estimated propensity error is not bounded"
    return total_radius, includes_clip, includes_prop, valid, note


def compute_uncertainty_interval(
    protocol: OffPolicyProtocol,
    estimator: EstimatorKind,
    inputs: UncertaintyInput,
) -> UncertaintyInterval | None:
    """Build a regime-valid uncertainty interval incorporating clipping and propensity bias.

    Parameters
    ----------
    protocol : OffPolicyProtocol
        Frozen evaluation protocol declaring uncertainty method and alpha.
    estimator : EstimatorKind
        Selected off-policy estimator.
    inputs : UncertaintyInput
        Point estimate, influence terms, support diagnostics, weight bound and raw weight sum.

    Returns
    -------
    UncertaintyInterval or None
        Interval summary, or ``None`` when ``protocol.uncertainty_method == 'none'``.
    """
    if protocol.uncertainty_method == "none":
        return None
    if len(inputs.terms) < _MIN_VARIANCE_SAMPLES:
        return UncertaintyInterval(
            method=protocol.uncertainty_method,
            alpha=protocol.alpha,
            valid_for_regime=False,
            note="At least two observed records are required for uncertainty estimation",
        )
    n = len(inputs.terms)
    mean_t = sum(inputs.terms) / n
    sample_var = sum((t - mean_t) ** 2 for t in inputs.terms) / (n - 1)
    stats = _SampleStats(count=n, variance=sample_var, se=math.sqrt(sample_var / n))
    base = _base_radius(protocol, estimator, stats, inputs.max_weight_bound)
    if base.radius is None:
        return UncertaintyInterval(
            method=protocol.uncertainty_method,
            alpha=protocol.alpha,
            standard_error=stats.se,
            time_uniform=base.time_uniform,
            valid_for_regime=False,
            note=base.note,
        )
    total_radius, includes_clip, includes_prop, valid, note = _apply_bias_adjustments(protocol, estimator, inputs, base)
    return UncertaintyInterval(
        method=protocol.uncertainty_method,
        alpha=protocol.alpha,
        lower=inputs.point_estimate - total_radius,
        upper=inputs.point_estimate + total_radius,
        half_width=total_radius,
        standard_error=stats.se,
        includes_clipping_bias=includes_clip,
        includes_propensity_error=includes_prop,
        time_uniform=base.time_uniform,
        valid_for_regime=valid,
        note=note,
    )
