"""Off-policy estimators with explicit support, clipping and sequential validity limits."""

from __future__ import annotations

import math

from coleman.evaluation.off_policy._support import WeightAudit, audit_support, validate_record_against_protocol
from coleman.evaluation.off_policy._uncertainty import UncertaintyInput, compute_uncertainty_interval
from coleman.evaluation.off_policy.contracts import (
    EstimatorKind,
    OffPolicyComparisonReport,
    OffPolicyDataset,
    OffPolicyDisposition,
    OffPolicyEstimate,
    OffPolicyProtocol,
    UncertaintyInterval,
)

_UNSUPPORTED_STATUS = "unsupported"
_SUPPORTED_STATUS = "supported"
_ESTIMATED_PROPENSITY = "estimated_propensity"
_INSUFFICIENT_EVIDENCE = "supported_insufficient_evidence"


def _check_fixed_uncertainty(protocol: OffPolicyProtocol, estimator: EstimatorKind) -> list[str]:
    """Validate fixed-sample interval assumptions against logging, dependence and inspection."""
    reasons: list[str] = []
    if protocol.uncertainty_method == "empirical_bernstein_fixed_v1" and estimator == "snips":
        reasons.append("empirical_bernstein_unsupported_for_snips_ratio")
    if protocol.logging_regime == "adaptive_logged":
        reasons.append("fixed_sample_interval_invalid_for_adaptive_logging")
    if protocol.temporal_dependence != "independent":
        reasons.append("fixed_sample_interval_invalid_for_temporal_dependence")
    if protocol.inspection_regime == "anytime_sequential":
        reasons.append("fixed_sample_interval_invalid_for_repeated_inspection")
    return reasons


def _check_uncertainty_regime(
    protocol: OffPolicyProtocol,
    estimator: EstimatorKind,
    audit: WeightAudit,
) -> list[str]:
    """Validate that the requested uncertainty procedure matches the declared regime."""
    method = protocol.uncertainty_method
    if method == "none":
        return []
    if method in {"normal_wald_iid_v1", "empirical_bernstein_fixed_v1"}:
        return _check_fixed_uncertainty(protocol, estimator)
    reasons: list[str] = []
    if protocol.temporal_dependence in {"serial_dependent", "clustered"}:
        reasons.append("martingale_cs_invalid_for_temporal_dependence")
    if estimator == "snips":
        reasons.append("anytime_cs_unsupported_for_snips_ratio")
    bounds_ready = protocol.reward_spec.minimum is not None and protocol.reward_spec.maximum is not None
    weight_ready = estimator == "dm" or audit.max_weight_bound is not None
    if not bounds_ready or not weight_ready:
        reasons.append("anytime_cs_requires_bounded_weighted_terms")
    return reasons


def _has_deterministic_support_gap(dataset: OffPolicyDataset) -> bool:
    """Return True when any record logs p=1.0 while target places mass elsewhere (pi_e < 1.0)."""
    return any(
        math.isclose(r.propensity, 1.0, rel_tol=0.0, abs_tol=1e-12)
        and not math.isclose(r.target_probability, 1.0, rel_tol=0.0, abs_tol=1e-12)
        for r in dataset.records
    )


def _deterministic_missing_support(
    protocol: OffPolicyProtocol,
    dataset: OffPolicyDataset,
    audit: WeightAudit,
) -> bool:
    """Return True when a deterministic log lacks support on target-weighted actions."""
    if protocol.lineage.propensity_source != "deterministic_logged":
        return False
    if audit.diagnostics.target_supported_zero_propensity_records > 0:
        return True
    return any(not math.isclose(r.target_probability, 1.0, rel_tol=0.0, abs_tol=1e-12) for r in dataset.records)


def _check_dr_provenance(protocol: OffPolicyProtocol) -> list[str]:
    """Validate DR direct-model fitting provenance against the uncertainty procedure."""
    prov = protocol.lineage.direct_model_provenance
    if prov == "in_sample_fitted":
        return ["dr_in_sample_direct_model_unsupported"]
    if prov == "cross_fitted":
        if protocol.uncertainty_method == "anytime_cs_martingale_v1":
            return ["dr_cross_fitted_not_predictable_for_martingale_cs"]
        if protocol.uncertainty_method == "empirical_bernstein_fixed_v1":
            return ["dr_cross_fitted_violates_iid_empirical_bernstein"]
    return []


def _check_support_gates(
    protocol: OffPolicyProtocol,
    dataset: OffPolicyDataset,
    estimator: EstimatorKind,
    audit: WeightAudit,
) -> list[str]:
    """Collect overlap, observation, propensity-support and DR provenance failures."""
    reasons = _check_dr_provenance(protocol) if estimator == "dr" else []
    if estimator == "dm":
        return reasons
    if not protocol.overlap_declared:
        reasons.append("overlap_not_declared")
    if audit.diagnostics.observed_reward_records == 0:
        reasons.append("no_observed_rewards")
    if _deterministic_missing_support(protocol, dataset, audit):
        reasons.append("deterministic_log_without_target_support")
    elif audit.diagnostics.target_supported_zero_propensity_records > 0 or _has_deterministic_support_gap(dataset):
        reasons.append("zero_propensity_on_target_support")
    if estimator == "snips" and math.isclose(audit.diagnostics.weight_sum, 0.0, abs_tol=0.0):
        reasons.append("zero_effective_weight_sum")
    return reasons


def _check_regime_and_support(
    protocol: OffPolicyProtocol,
    dataset: OffPolicyDataset,
    estimator: EstimatorKind,
    audit: WeightAudit,
) -> list[str]:
    """Collect hard unsupported reasons before computing any estimate."""
    reasons: list[str] = []
    if protocol.objective_kind != "policy_value_estimation":
        reasons.append("objective_kind_unsupported")
    if protocol.trajectory_coupling == "stateful_feedback_coupled":
        reasons.append("stateful_trajectory_unsupported")
    if (
        protocol.logging_regime == "observational_conditional"
        and protocol.identification_basis != "conditional_ignorability_declared"
    ):
        reasons.append("unidentified_observational_propensity")
    if protocol.identification_basis == "unverified_propensity_model":
        reasons.append("unverified_propensity_model")
    reasons.extend(_check_support_gates(protocol, dataset, estimator, audit))
    reasons.extend(_check_uncertainty_regime(protocol, estimator, audit))
    return reasons


def _dm_terms(dataset: OffPolicyDataset) -> tuple[float, tuple[float, ...], list[str]]:
    """Compute direct-method point estimate and terms."""
    if any(r.target_direct_value is None for r in dataset.records):
        return 0.0, (), ["missing_target_direct_values"]
    terms = tuple(float(r.target_direct_value) for r in dataset.records if r.target_direct_value is not None)
    return sum(terms) / len(terms), terms, []


def _ipw_terms(audit: WeightAudit) -> tuple[float, tuple[float, ...], list[str]]:
    """Compute Horvitz-Thompson inverse propensity weighting estimate and terms."""
    terms = tuple(
        w * float(r.reward)
        for w, r in zip(audit.effective_weights, audit.observed_records, strict=True)
        if r.reward is not None
    )
    return sum(terms) / len(terms), terms, []


def _snips_terms(audit: WeightAudit) -> tuple[float, tuple[float, ...], list[str]]:
    """Compute self-normalized IPS estimate and linearized influence terms."""
    weighted_sum = sum(
        w * float(r.reward)
        for w, r in zip(audit.effective_weights, audit.observed_records, strict=True)
        if r.reward is not None
    )
    v_hat = weighted_sum / audit.diagnostics.weight_sum
    mean_w = audit.diagnostics.weight_sum / len(audit.observed_records)
    terms = tuple(
        (w * (float(r.reward) - v_hat)) / mean_w
        for w, r in zip(audit.effective_weights, audit.observed_records, strict=True)
        if r.reward is not None
    )
    return v_hat, terms, []


def _dr_terms(audit: WeightAudit) -> tuple[float, tuple[float, ...], list[str]]:
    """Compute doubly robust (Dudik et al., 2011) estimate and terms."""
    if any(r.direct_model_prediction is None or r.target_direct_value is None for r in audit.observed_records):
        return 0.0, (), ["missing_direct_model_predictions"]
    terms = tuple(
        float(r.target_direct_value) + w * (float(r.reward) - float(r.direct_model_prediction))
        for w, r in zip(audit.effective_weights, audit.observed_records, strict=True)
        if r.reward is not None and r.direct_model_prediction is not None and r.target_direct_value is not None
    )
    return sum(terms) / len(terms), terms, []


def _compute_estimator_terms(
    estimator: EstimatorKind,
    audit: WeightAudit,
    dataset: OffPolicyDataset,
) -> tuple[float, tuple[float, ...], list[str]]:
    """Dispatch point estimate and per-observation influence terms."""
    if estimator == "dm":
        return _dm_terms(dataset)
    if estimator == "ipw":
        return _ipw_terms(audit)
    if estimator == "snips":
        return _snips_terms(audit)
    return _dr_terms(audit)


def _clipping_may_bias_population(protocol: OffPolicyProtocol, audit: WeightAudit) -> bool:
    """Return True when configured clipping can truncate population weights."""
    if protocol.clip_threshold is None:
        return False
    if audit.clipping_active:
        return True
    if protocol.propensity_floor is None or audit.diagnostics.below_floor_records > 0:
        return True
    return (1.0 / protocol.propensity_floor) > protocol.clip_threshold


def _collect_caution_notes(
    protocol: OffPolicyProtocol,
    estimator: EstimatorKind,
    audit: WeightAudit,
    uncertainty: UncertaintyInterval | None,
) -> list[str]:
    """Collect non-fatal support, ESS and approximation caveats."""
    notes: list[str] = []
    if audit.diagnostics.missing_reward_records > 0:
        notes.append("missing_reward_observations_preserve_fallback")
    if audit.diagnostics.below_floor_records > 0:
        notes.append("propensities_below_declared_floor")
    if audit.diagnostics.effective_sample_size < protocol.minimum_effective_sample_size:
        notes.append("effective_sample_size_below_minimum")
    if _clipping_may_bias_population(protocol, audit):
        notes.append("configured_clipping_population_bias_no_promotion")
    if audit.clipping_active and (uncertainty is None or not uncertainty.includes_clipping_bias):
        notes.append("unbounded_clipping_bias_no_promotion")
    if protocol.lineage.propensity_source == _ESTIMATED_PROPENSITY and (
        uncertainty is None or not uncertainty.includes_propensity_error
    ):
        notes.append("unbounded_estimated_propensity_no_promotion")
    if estimator == "dr" and protocol.lineage.direct_model_provenance == "unspecified":
        notes.append("dr_direct_model_provenance_unspecified_no_promotion")
    if estimator == "dr" and protocol.lineage.direct_model_provenance == "cross_fitted":
        notes.append("dr_cross_fitted_dependence_no_promotion")
    return notes


def _classify_disposition(
    protocol: OffPolicyProtocol,
    estimator: EstimatorKind,
    audit: WeightAudit,
    uncertainty: UncertaintyInterval | None,
) -> tuple[OffPolicyDisposition, list[str]]:
    """Assign conservative promotion disposition preserving fallback on incomplete evidence."""
    if estimator == "dm":
        return "supported_approximate_no_promotion", ["direct_method_model_dependent_no_promotion"]
    notes = _collect_caution_notes(protocol, estimator, audit, uncertainty)
    approx_tags = {
        "configured_clipping_population_bias_no_promotion",
        "unbounded_clipping_bias_no_promotion",
        "unbounded_estimated_propensity_no_promotion",
        "dr_direct_model_provenance_unspecified_no_promotion",
        "dr_cross_fitted_dependence_no_promotion",
    }
    if any(tag in approx_tags for tag in notes):
        return "supported_approximate_no_promotion", notes
    if (
        notes
        or uncertainty is None
        or not uncertainty.valid_for_regime
        or uncertainty.lower is None
        or uncertainty.upper is None
    ):
        if uncertainty is None or not uncertainty.valid_for_regime:
            notes.append("uncertainty_interval_unavailable")
        return _INSUFFICIENT_EVIDENCE, notes
    if protocol.baseline_value is None:
        return _INSUFFICIENT_EVIDENCE, ["no_baseline_threshold_declared"]
    if protocol.direction == "maximize":
        clears = uncertainty.lower >= protocol.baseline_value + protocol.practical_effect
    else:
        clears = uncertainty.upper <= protocol.baseline_value - protocol.practical_effect
    if clears:
        return "supported_promotable", ["clears_baseline_with_valid_uncertainty"]
    return _INSUFFICIENT_EVIDENCE, ["interval_does_not_clear_baseline_practical_effect"]


def _unsupported_estimate(
    protocol: OffPolicyProtocol,
    dataset: OffPolicyDataset,
    estimator: EstimatorKind,
    audit: WeightAudit,
    reasons: list[str],
) -> OffPolicyEstimate:
    """Build a first-class unsupported OffPolicyEstimate."""
    return OffPolicyEstimate(
        schema_version=1,
        estimator=estimator,
        protocol_id=protocol.protocol_id,
        dataset_id=dataset.dataset_id,
        protocol_fingerprint=protocol.fingerprint,
        data_fingerprint=dataset.data_fingerprint,
        lineage=protocol.lineage,
        status=_UNSUPPORTED_STATUS,
        disposition=_UNSUPPORTED_STATUS,
        reasons=tuple(reasons),
        point_estimate=None,
        reward_unit=protocol.reward_spec.semantics.unit,
        support=audit.diagnostics,
        uncertainty=None,
        propensity_uncertainty_retained=protocol.lineage.propensity_source == _ESTIMATED_PROPENSITY,
    )


def evaluate_off_policy(
    protocol: OffPolicyProtocol,
    dataset: OffPolicyDataset,
    estimator: EstimatorKind = "dr",
) -> OffPolicyEstimate:
    """Evaluate one target policy from logged data under explicit support and regime gates.

    Parameters
    ----------
    protocol : OffPolicyProtocol
        Frozen identification, support, regime and uncertainty contract.
    dataset : OffPolicyDataset
        Logged action, propensity and reward records.
    estimator : {'ipw', 'snips', 'dr', 'dm'}, optional
        Off-policy estimator to execute, default ``'dr'``.

    Returns
    -------
    OffPolicyEstimate
        Versioned estimate with first-class ``unsupported`` status whenever
        identification, support, trajectory or uncertainty assumptions fail.

    Raises
    ------
    ValueError
        If record units, declared reward bounds or propensity scopes are violated.
    """
    for record in dataset.records:
        validate_record_against_protocol(protocol, record)
    audit = audit_support(protocol, dataset, estimator)
    hard_reasons = _check_regime_and_support(protocol, dataset, estimator, audit)
    if hard_reasons:
        return _unsupported_estimate(protocol, dataset, estimator, audit, hard_reasons)
    point_estimate, terms, estimator_reasons = _compute_estimator_terms(estimator, audit, dataset)
    if estimator_reasons:
        return _unsupported_estimate(protocol, dataset, estimator, audit, estimator_reasons)
    uncertainty = compute_uncertainty_interval(
        protocol,
        estimator,
        UncertaintyInput(
            point_estimate=point_estimate,
            terms=terms,
            diagnostics=audit.diagnostics,
            max_weight_bound=audit.max_weight_bound,
            raw_weight_sum=audit.raw_weight_sum,
        ),
    )
    disposition, notes = _classify_disposition(protocol, estimator, audit, uncertainty)
    return OffPolicyEstimate(
        schema_version=1,
        estimator=estimator,
        protocol_id=protocol.protocol_id,
        dataset_id=dataset.dataset_id,
        protocol_fingerprint=protocol.fingerprint,
        data_fingerprint=dataset.data_fingerprint,
        lineage=protocol.lineage,
        status=_SUPPORTED_STATUS,
        disposition=disposition,
        reasons=tuple(notes),
        point_estimate=point_estimate,
        reward_unit=protocol.reward_spec.semantics.unit,
        support=audit.diagnostics,
        uncertainty=uncertainty,
        propensity_uncertainty_retained=protocol.lineage.propensity_source == _ESTIMATED_PROPENSITY,
    )


def compare_off_policy_estimators(
    protocol: OffPolicyProtocol,
    dataset: OffPolicyDataset,
    estimators: tuple[EstimatorKind, ...] = ("ipw", "snips", "dr"),
) -> OffPolicyComparisonReport:
    """Evaluate multiple off-policy estimators on one frozen protocol and dataset.

    Parameters
    ----------
    protocol : OffPolicyProtocol
        Frozen evaluation contract shared by all estimators.
    dataset : OffPolicyDataset
        Logged observations shared by all estimators.
    estimators : tuple of {'ipw', 'snips', 'dr', 'dm'}, optional
        Nonempty unique sequence of estimators to compare.

    Returns
    -------
    OffPolicyComparisonReport
        Versioned comparison report bound to protocol and data fingerprints.

    Raises
    ------
    ValueError
        If ``estimators`` is empty or contains duplicates.
    """
    if not estimators or len(set(estimators)) != len(estimators):
        raise ValueError("estimators must be nonempty and contain unique estimator kinds")
    results = tuple(evaluate_off_policy(protocol, dataset, estimator=kind) for kind in estimators)
    return OffPolicyComparisonReport(
        schema_version=1,
        protocol_id=protocol.protocol_id,
        dataset_id=dataset.dataset_id,
        protocol_fingerprint=protocol.fingerprint,
        data_fingerprint=dataset.data_fingerprint,
        estimates=results,
    )
