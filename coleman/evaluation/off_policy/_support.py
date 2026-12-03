"""Support, weight clipping, Kish ESS and record validation helpers for off-policy evaluation."""

from __future__ import annotations

import math
from typing import NamedTuple

from coleman.evaluation.off_policy._uncertainty import max_abs_reward, reward_span
from coleman.evaluation.off_policy.contracts import (
    EstimatorKind,
    LoggedActionRecord,
    OffPolicyDataset,
    OffPolicyProtocol,
    SupportDiagnostics,
)


class WeightAudit(NamedTuple):
    """Per-dataset weight, clipping and support audit results."""

    observed_records: tuple[LoggedActionRecord, ...]
    effective_weights: tuple[float, ...]
    excess_weights: tuple[float, ...]
    diagnostics: SupportDiagnostics
    max_weight_bound: float | None
    raw_weight_sum: float
    clipping_active: bool


class _PropensitySummary(NamedTuple):
    """Propensity zero, floor, minimum and restriction summary."""

    zero_count: int
    target_zero: int
    below_floor: int
    min_propensity: float
    min_positive: float | None
    restrictions: tuple[str, ...]


def _check_scalar_bounds(
    protocol: OffPolicyProtocol,
    obs_id: str,
    field_name: str,
    value: float | None,
) -> None:
    """Reject a scalar field outside declared inclusive reward bounds."""
    if value is None:
        return
    lower = protocol.reward_spec.minimum
    upper = protocol.reward_spec.maximum
    if lower is not None and value < lower:
        raise ValueError(f"Record {obs_id} {field_name} {value} below declared minimum {lower}")
    if upper is not None and value > upper:
        raise ValueError(f"Record {obs_id} {field_name} {value} above declared maximum {upper}")


def validate_record_against_protocol(protocol: OffPolicyProtocol, record: LoggedActionRecord) -> None:
    """Validate unit, reward and direct-model bounds, and propensity scope for one record.

    Parameters
    ----------
    protocol : OffPolicyProtocol
        Frozen evaluation protocol declaring expected units, bounds and scope.
    record : LoggedActionRecord
        Single logged action record to check.

    Raises
    ------
    ValueError
        If unit, inclusive reward bounds or propensity scope metadata fail.
    """
    expected_unit = protocol.reward_spec.semantics.unit
    if record.reward_unit != expected_unit:
        raise ValueError(
            f"Record {record.observation_id} reward_unit {record.reward_unit!r} "
            f"differs from protocol unit {expected_unit!r}"
        )
    _check_scalar_bounds(protocol, record.observation_id, "reward", record.reward)
    _check_scalar_bounds(protocol, record.observation_id, "direct_model_prediction", record.direct_model_prediction)
    _check_scalar_bounds(protocol, record.observation_id, "target_direct_value", record.target_direct_value)
    scope = protocol.lineage.propensity_scope
    if scope == "item_position" and record.position is None:
        raise ValueError(f"Record {record.observation_id} missing position for item_position propensity_scope")
    if scope == "whole_slate" and record.slate_actions is None:
        raise ValueError(f"Record {record.observation_id} missing slate_actions for whole_slate propensity_scope")


def _effective_weight(
    record: LoggedActionRecord,
    clip_threshold: float | None,
) -> tuple[float, float, float | None, bool]:
    """Return effective weight, excess weight, raw weight and clipped flag for one record."""
    if math.isclose(record.propensity, 0.0, abs_tol=0.0):
        return 0.0, 0.0, None, False
    w_raw = record.target_probability / record.propensity
    if clip_threshold is not None and w_raw > clip_threshold:
        return clip_threshold, w_raw - clip_threshold, w_raw, True
    return w_raw, 0.0, w_raw, False


def _kish_ess(weights: list[float], n_obs: int) -> tuple[float, float, float]:
    """Compute weight sum, Kish effective sample size and ESS/n ratio."""
    w_sum = sum(weights)
    w_sq_sum = sum(w * w for w in weights)
    ess = (w_sum * w_sum) / w_sq_sum if w_sq_sum > 0.0 else 0.0
    ess_ratio = ess / n_obs if n_obs > 0 else 0.0
    return w_sum, ess, ess_ratio


def _propensity_summary(records: tuple[LoggedActionRecord, ...], floor: float | None) -> _PropensitySummary:
    """Summarize propensity zeros, floor violations, minima and sampling restrictions."""
    props = [record.propensity for record in records]
    pos_props = [p for p in props if not math.isclose(p, 0.0, abs_tol=0.0)]
    target_zero = sum(1 for r in records if math.isclose(r.propensity, 0.0, abs_tol=0.0) and r.target_probability > 0.0)
    below_floor = sum(1 for p in props if p < floor) if floor is not None else 0
    restrictions = tuple(sorted({r.sampling_restriction for r in records if r.sampling_restriction is not None}))
    return _PropensitySummary(
        zero_count=len(props) - len(pos_props),
        target_zero=target_zero,
        below_floor=below_floor,
        min_propensity=min(props),
        min_positive=min(pos_props) if pos_props else None,
        restrictions=restrictions,
    )


def _max_weight_bound(protocol: OffPolicyProtocol, below_floor: int) -> float | None:
    """Return valid upper bound on importance weights when clipping or an unviolated floor holds."""
    if protocol.clip_threshold is not None:
        return protocol.clip_threshold
    if protocol.propensity_floor is not None and below_floor == 0:
        return 1.0 / protocol.propensity_floor
    return None


def _clipping_bias_bound(
    protocol: OffPolicyProtocol,
    estimator: EstimatorKind,
    excess_sum: float,
    raw_weight_sum: float,
    n_obs: int,
) -> float | None:
    """Return estimator-aware worst-case clipping bias bound when reward bounds exist."""
    if estimator == "dm" or math.isclose(excess_sum, 0.0, abs_tol=0.0) or n_obs == 0:
        return None
    if estimator == "snips":
        span = reward_span(protocol)
        return (excess_sum / raw_weight_sum) * span if span is not None and raw_weight_sum > 0.0 else None
    scale = max_abs_reward(protocol) if estimator == "ipw" else reward_span(protocol)
    return (excess_sum / n_obs) * scale if scale is not None else None


def audit_support(protocol: OffPolicyProtocol, dataset: OffPolicyDataset, estimator: EstimatorKind) -> WeightAudit:
    """Compute support counts, clipped weights, Kish ESS and estimator-aware clipping bias bound.

    Parameters
    ----------
    protocol : OffPolicyProtocol
        Frozen evaluation protocol.
    dataset : OffPolicyDataset
        Logged observations.
    estimator : EstimatorKind
        Selected off-policy estimator.

    Returns
    -------
    WeightAudit
        Effective weights, excess weights, diagnostics and weight bounds.
    """
    observed = [record for record in dataset.records if record.reward is not None]
    summary = _propensity_summary(dataset.records, protocol.propensity_floor)
    weighted = [_effective_weight(r, protocol.clip_threshold) for r in observed]
    eff_weights = [item[0] for item in weighted]
    excess_weights = [item[1] for item in weighted]
    raw_weights = [item[2] for item in weighted if item[2] is not None]
    clipped = sum(1 for item in weighted if item[3])
    w_sum, ess, ess_ratio = _kish_ess(eff_weights, len(observed))
    raw_sum = w_sum + sum(excess_weights)
    diagnostics = SupportDiagnostics(
        total_records=len(dataset.records),
        observed_reward_records=len(observed),
        missing_reward_records=len(dataset.records) - len(observed),
        zero_propensity_records=summary.zero_count,
        target_supported_zero_propensity_records=summary.target_zero,
        below_floor_records=summary.below_floor,
        clipped_records=clipped,
        min_propensity=summary.min_propensity,
        min_positive_propensity=summary.min_positive,
        max_unclipped_weight=max(raw_weights) if raw_weights else None,
        max_effective_weight=max(eff_weights) if raw_weights else None,
        weight_sum=w_sum,
        effective_sample_size=ess,
        effective_sample_ratio=ess_ratio,
        clipping_bias_bound=_clipping_bias_bound(protocol, estimator, sum(excess_weights), raw_sum, len(observed)),
        sampling_restrictions=summary.restrictions,
    )
    return WeightAudit(
        observed_records=tuple(observed),
        effective_weights=tuple(eff_weights),
        excess_weights=tuple(excess_weights),
        diagnostics=diagnostics,
        max_weight_bound=_max_weight_bound(protocol, summary.below_floor),
        raw_weight_sum=raw_sum,
        clipping_active=clipped > 0,
    )
