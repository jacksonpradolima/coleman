"""Qualification tests for optional off-policy estimators, support and sequential limits."""

from __future__ import annotations

import datetime as dt
import json
import math
import random
import subprocess
import sys
import sysconfig
from pathlib import Path

import pytest

from coleman.core.identity import Reference
from coleman.core.numeric import ScalarSpec
from coleman.core.primitives import fingerprint
from coleman.core.units import UnitSemantics
from coleman.evaluation.off_policy import (
    AdapterCapability,
    ExternalAdapterResult,
    ExternalOPEOutput,
    LoggedActionRecord,
    OffPolicyComparisonReport,
    OffPolicyDataset,
    OffPolicyProtocol,
    PropensityLineage,
    ProtectedExposureAttestation,
    compare_off_policy_estimators,
    evaluate_off_policy,
    execute_external_ope_adapter,
)

ROOT = Path(__file__).parents[2]
GOLDEN_FIXTURE = ROOT / "tests/fixtures/evaluation/off_policy_v1.json"
BASE_TS = dt.datetime(2026, 5, 1, 12, 0, tzinfo=dt.UTC)
DATA_FP = fingerprint({"dataset": "off-policy-unit-v1"})


def _reward_spec(*, minimum: float | None = 0.0, maximum: float | None = 1.0, unit: str = "1") -> ScalarSpec:
    return ScalarSpec(
        dimension=Reference(id="ci-fault-detection-reward", version="1.0.0"),
        role="reward",
        semantics=UnitSemantics(unit=unit, meaning="dimensionless_reward"),
        minimum=minimum,
        maximum=maximum,
    )


def _lineage(
    *,
    propensity_source: str = "exact_logged",
    propensity_scope: str = "action",
    propensity_model: Reference | None = None,
    propensity_error_bound: float | None = None,
    direct_model_provenance: str = "independent_pre_outcome",
) -> PropensityLineage:
    return PropensityLineage(
        behavior_policy=Reference(id="behavior-eps-greedy", version="1.0.0"),
        target_policy=Reference(id="target-contextual-v2", version="2.0.0"),
        propensity_model=propensity_model,
        propensity_source=propensity_source,  # type: ignore[arg-type]
        propensity_scope=propensity_scope,  # type: ignore[arg-type]
        propensity_error_bound=propensity_error_bound,
        direct_model_provenance=direct_model_provenance,  # type: ignore[arg-type]
    )


def _protocol(**overrides: object) -> OffPolicyProtocol:
    defaults: dict[str, object] = {
        "schema_version": 1,
        "protocol_id": "ope-proto-v1",
        "objective_kind": "policy_value_estimation",
        "direction": "maximize",
        "reward_spec": _reward_spec(),
        "lineage": _lineage(),
        "observation_mechanism": "realized_chosen_only",
        "logging_regime": "stationary_randomized",
        "identification_basis": "randomized_logged_propensity",
        "overlap_declared": True,
        "propensity_floor": 0.1,
        "temporal_dependence": "independent",
        "inspection_regime": "fixed_sample",
        "trajectory_coupling": "contextual_one_step",
        "uncertainty_method": "empirical_bernstein_fixed_v1",
        "alpha": 0.05,
        "clip_threshold": None,
        "minimum_effective_sample_size": 2.0,
        "baseline_value": None,
        "practical_effect": 0.0,
        "protected_holdout_id": None,
    }
    defaults.update(overrides)
    return OffPolicyProtocol(**defaults)  # type: ignore[arg-type]


def _record(
    obs_id: str,
    *,
    context_id: str = "ctx-0",
    offset_s: int = 0,
    action_id: str = "a0",
    propensity: float = 0.5,
    target_probability: float = 0.5,
    reward: float | None = 1.0,
    reward_status: str = "observed",
    reward_unit: str = "1",
    direct_model_prediction: float | None = None,
    target_direct_value: float | None = None,
    position: int | None = None,
    slate_actions: tuple[str, ...] | None = None,
    sampling_restriction: str | None = None,
) -> LoggedActionRecord:
    return LoggedActionRecord(
        observation_id=obs_id,
        context_id=context_id,
        timestamp=BASE_TS + dt.timedelta(seconds=offset_s),
        action_id=action_id,
        position=position,
        slate_actions=slate_actions,
        propensity=propensity,
        target_probability=target_probability,
        reward=reward,
        reward_status=reward_status,  # type: ignore[arg-type]
        reward_unit=reward_unit,
        direct_model_prediction=direct_model_prediction,
        target_direct_value=target_direct_value,
        origin="synthetic",
        sampling_restriction=sampling_restriction,
    )


def test_tiny_exact_oracle_matches_ipw_snips_dr_and_exact_expectation() -> None:
    """Independent hand-computed oracle matches IPW, SNIPS, DR, DM and exact finite expectation."""
    # Exact 2-action stochastic logger: p(a0)=0.25, p(a1)=0.75; pi_e(a0)=0.6, pi_e(a1)=0.4.
    # Deterministic rewards r(a0)=1.0, r(a1)=0.2 -> true V(pi_e) = 0.6*1.0 + 0.4*0.2 = 0.68.
    # Exact expectation of 1-sample IPW: 0.25*(0.6/0.25)*1.0 + 0.75*(0.4/0.75)*0.2 = 0.68.
    records = (
        _record(
            "o0",
            offset_s=0,
            action_id="a0",
            propensity=0.25,
            target_probability=0.6,
            reward=1.0,
            direct_model_prediction=0.9,
            target_direct_value=0.66,
        ),
        _record(
            "o1",
            offset_s=1,
            action_id="a1",
            propensity=0.75,
            target_probability=0.4,
            reward=0.2,
            direct_model_prediction=0.3,
            target_direct_value=0.66,
        ),
        _record(
            "o2",
            offset_s=2,
            action_id="a1",
            propensity=0.75,
            target_probability=0.4,
            reward=0.2,
            direct_model_prediction=0.3,
            target_direct_value=0.66,
        ),
        _record(
            "o3",
            offset_s=3,
            action_id="a1",
            propensity=0.75,
            target_probability=0.4,
            reward=0.2,
            direct_model_prediction=0.3,
            target_direct_value=0.66,
        ),
    )
    dataset = OffPolicyDataset(schema_version=1, dataset_id="tiny-oracle", data_fingerprint=DATA_FP, records=records)
    protocol = _protocol(uncertainty_method="normal_wald_iid_v1")
    report = compare_off_policy_estimators(protocol, dataset, estimators=("ipw", "snips", "dr", "dm"))
    by_kind = {est.estimator: est for est in report.estimates}

    # Exact weights: w0 = 0.6/0.25 = 2.4; w1=w2=w3 = 0.4/0.75 = 8/15.
    # sum(w) = 2.4 + 3*(8/15) = 2.4 + 1.6 = 4.0 -> mean(w) = 1.0!
    # IPW = (2.4*1.0 + 3*(8/15)*0.2) / 4 = (2.4 + 0.32) / 4 = 0.68 (exact!).
    assert math.isclose(by_kind["ipw"].point_estimate or 0.0, 0.68, rel_tol=0.0, abs_tol=1e-12)
    # SNIPS = 2.72 / 4.0 = 0.68.
    assert math.isclose(by_kind["snips"].point_estimate or 0.0, 0.68, rel_tol=0.0, abs_tol=1e-12)
    # DR: 0.66 + (2.4*(1.0-0.9) + 3*(8/15)*(0.2-0.3)) / 4 = 0.66 + (0.24 - 0.16) / 4 = 0.68 (exact!).
    assert math.isclose(by_kind["dr"].point_estimate or 0.0, 0.68, rel_tol=0.0, abs_tol=1e-12)
    # DM = 0.66 (biased because q_hat is imperfect), and DM never promotes.
    assert math.isclose(by_kind["dm"].point_estimate or 0.0, 0.66, rel_tol=0.0, abs_tol=1e-12)
    assert by_kind["dm"].disposition == "supported_approximate_no_promotion"

    # Kish ESS: sum(w)^2 / sum(w^2) = 16 / (5.76 + 3*(64/225)) = 16 / (5.76 + 0.8533333333...)
    expected_ess = 16.0 / (2.4**2 + 3.0 * (8.0 / 15.0) ** 2)
    assert math.isclose(by_kind["ipw"].support.effective_sample_size, expected_ess, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(by_kind["ipw"].support.weight_sum, 4.0, rel_tol=1e-12, abs_tol=1e-12)


def test_dr_is_exact_under_exact_direct_model_even_with_misspecified_propensity() -> None:
    """DR recovers exact policy value when q_hat is exact despite wrong propensities."""
    records = (
        _record(
            "m0",
            offset_s=0,
            action_id="a0",
            propensity=0.9,
            target_probability=0.7,
            reward=0.8,
            direct_model_prediction=0.8,
            target_direct_value=0.62,
        ),
        _record(
            "m1",
            offset_s=1,
            action_id="a1",
            propensity=0.1,
            target_probability=0.3,
            reward=0.2,
            direct_model_prediction=0.2,
            target_direct_value=0.62,
        ),
    )
    dataset = OffPolicyDataset(schema_version=1, dataset_id="dr-exact-dm", data_fingerprint=DATA_FP, records=records)
    protocol = _protocol(
        lineage=_lineage(
            propensity_source="estimated_propensity",
            propensity_model=Reference(id="prop-logistic", version="0.1.0"),
        ),
        uncertainty_method="normal_wald_iid_v1",
    )
    dr_est = evaluate_off_policy(protocol, dataset, estimator="dr")
    assert dr_est.status == "supported"
    assert math.isclose(dr_est.point_estimate or 0.0, 0.62, rel_tol=0.0, abs_tol=1e-12)
    assert dr_est.propensity_uncertainty_retained is True
    # Without propensity_error_bound, estimated propensity cannot auto-promote.
    assert dr_est.disposition == "supported_approximate_no_promotion"


def test_tiny_overlap_clipping_bias_bound_and_unbounded_clipping_limit() -> None:
    """Tiny overlap records trigger clipping, exact bias bound, and conservative interval widening."""
    records = (
        _record("c0", offset_s=0, action_id="a0", propensity=0.02, target_probability=0.8, reward=1.0),
        _record("c1", offset_s=1, action_id="a1", propensity=0.98, target_probability=0.2, reward=0.4),
        _record("c2", offset_s=2, action_id="a1", propensity=0.98, target_probability=0.2, reward=0.4),
        _record("c3", offset_s=3, action_id="a1", propensity=0.98, target_probability=0.2, reward=0.4),
    )
    dataset = OffPolicyDataset(schema_version=1, dataset_id="tiny-overlap", data_fingerprint=DATA_FP, records=records)
    protocol = _protocol(clip_threshold=5.0, propensity_floor=0.05, uncertainty_method="normal_wald_iid_v1")
    est = evaluate_off_policy(protocol, dataset, estimator="ipw")

    # c0 raw weight = 0.8/0.02 = 40.0, clipped to 5.0 -> excess = 35.0.
    # max_abs_reward = 1.0 -> clipping_bias_bound = 35.0 / 4 = 8.75.
    assert est.status == "supported"
    assert est.support.clipped_records == 1
    assert est.support.below_floor_records == 1
    assert math.isclose(est.support.max_unclipped_weight or 0.0, 40.0, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(est.support.max_effective_weight or 0.0, 5.0, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(est.support.clipping_bias_bound or 0.0, 8.75, rel_tol=1e-12, abs_tol=1e-12)
    assert est.uncertainty is not None
    assert est.uncertainty.includes_clipping_bias is True
    assert (est.uncertainty.half_width or 0.0) >= 8.75

    # Without reward bounds, clipping bias cannot be bounded -> no promotion.
    unbounded_proto = _protocol(
        reward_spec=_reward_spec(minimum=None, maximum=None),
        clip_threshold=5.0,
        uncertainty_method="normal_wald_iid_v1",
    )
    unbounded_est = evaluate_off_policy(unbounded_proto, dataset, estimator="ipw")
    assert unbounded_est.support.clipping_bias_bound is None
    assert unbounded_est.disposition == "supported_approximate_no_promotion"


def test_deterministic_log_without_target_support_and_zero_propensity_return_unsupported() -> None:
    """Deterministic logs without target support and zero propensities produce first-class unsupported."""
    records = (
        _record("d0", offset_s=0, action_id="a0", propensity=1.0, target_probability=0.0, reward=0.3),
        _record("d1", offset_s=1, action_id="a1", propensity=0.0, target_probability=1.0, reward=0.9),
    )
    dataset = OffPolicyDataset(schema_version=1, dataset_id="det-log", data_fingerprint=DATA_FP, records=records)
    det_proto = _protocol(lineage=_lineage(propensity_source="deterministic_logged"))
    det_est = evaluate_off_policy(det_proto, dataset, estimator="ipw")
    assert det_est.status == "unsupported"
    assert det_est.disposition == "unsupported"
    assert det_est.point_estimate is None
    assert "deterministic_log_without_target_support" in det_est.reasons
    assert det_est.support.target_supported_zero_propensity_records == 1

    rand_proto = _protocol(lineage=_lineage(propensity_source="exact_logged"))
    rand_est = evaluate_off_policy(rand_proto, dataset, estimator="ipw")
    assert rand_est.status == "unsupported"
    assert "zero_propensity_on_target_support" in rand_est.reasons


def test_unidentified_observational_and_stateful_trajectory_return_unsupported() -> None:
    """Estimated propensity without conditional identification and stateful trajectories return unsupported."""
    records = (
        _record("s0", offset_s=0, propensity=0.5, target_probability=0.5, reward=0.6),
        _record("s1", offset_s=1, propensity=0.5, target_probability=0.5, reward=0.8),
    )
    dataset = OffPolicyDataset(schema_version=1, dataset_id="regime-checks", data_fingerprint=DATA_FP, records=records)

    obs_proto = _protocol(
        logging_regime="observational_conditional",
        identification_basis="unverified_propensity_model",
        lineage=_lineage(
            propensity_source="estimated_propensity",
            propensity_model=Reference(id="prop-gbm", version="1.0.0"),
        ),
    )
    obs_est = evaluate_off_policy(obs_proto, dataset, estimator="ipw")
    assert obs_est.status == "unsupported"
    assert "unidentified_observational_propensity" in obs_est.reasons

    stateful_proto = _protocol(trajectory_coupling="stateful_feedback_coupled")
    stateful_est = evaluate_off_policy(stateful_proto, dataset, estimator="ipw")
    assert stateful_est.status == "unsupported"
    assert "stateful_trajectory_unsupported" in stateful_est.reasons


def test_adaptive_logging_and_repeated_monitoring_reject_fixed_sample_and_accept_martingale_cs() -> None:
    """Adaptive logging and repeated inspection reject fixed-sample intervals and support anytime CS."""
    rng = random.Random(37701)
    records: list[LoggedActionRecord] = []
    # Adaptive behavior policy whose exploration probability depends on running observed average.
    running_sum = 0.0
    for idx in range(300):
        avg = (running_sum / idx) if idx > 0 else 0.5
        p_a0 = min(0.8, max(0.2, 0.3 + 0.4 * avg))
        if rng.random() < p_a0:
            action = "a0"
            prop = p_a0
            target_p = 0.7
            reward = 1.0 if rng.random() < 0.8 else 0.0
        else:
            action = "a1"
            prop = 1.0 - p_a0
            target_p = 0.3
            reward = 1.0 if rng.random() < 0.2 else 0.0
        running_sum += reward
        records.append(
            _record(
                f"ad-{idx}",
                offset_s=idx,
                action_id=action,
                propensity=prop,
                target_probability=target_p,
                reward=reward,
            )
        )
    # True target value: 0.7 * 0.8 + 0.3 * 0.2 = 0.62.
    true_value = 0.62
    dataset = OffPolicyDataset(
        schema_version=1, dataset_id="adaptive-stream", data_fingerprint=DATA_FP, records=tuple(records)
    )

    fixed_proto = _protocol(
        logging_regime="adaptive_logged",
        temporal_dependence="martingale_adaptive",
        inspection_regime="anytime_sequential",
        propensity_floor=0.2,
        uncertainty_method="normal_wald_iid_v1",
    )
    rejected = evaluate_off_policy(fixed_proto, dataset, estimator="ipw")
    assert rejected.status == "unsupported"
    assert "fixed_sample_interval_invalid_for_adaptive_logging" in rejected.reasons
    assert "fixed_sample_interval_invalid_for_repeated_inspection" in rejected.reasons

    cs_proto = _protocol(
        logging_regime="adaptive_logged",
        temporal_dependence="martingale_adaptive",
        inspection_regime="anytime_sequential",
        propensity_floor=0.2,
        uncertainty_method="anytime_cs_martingale_v1",
        minimum_effective_sample_size=20.0,
        baseline_value=0.35,
        practical_effect=0.02,
    )
    # Repeated optional-stopping checkpoints all cover the true value.
    for prefix_n in (50, 150, 300):
        sub_ds = OffPolicyDataset(
            schema_version=1,
            dataset_id=f"adaptive-prefix-{prefix_n}",
            data_fingerprint=DATA_FP,
            records=tuple(records[:prefix_n]),
        )
        est = evaluate_off_policy(cs_proto, sub_ds, estimator="ipw")
        assert est.status == "supported"
        assert est.uncertainty is not None
        assert est.uncertainty.time_uniform is True
        assert est.uncertainty.valid_for_regime is True
        assert est.uncertainty.lower is not None
        assert est.uncertainty.upper is not None
        assert est.uncertainty.lower <= true_value <= est.uncertainty.upper

    # Serial dependence and SNIPS ratio are rejected under martingale CS.
    serial_proto = _protocol(
        temporal_dependence="serial_dependent",
        inspection_regime="anytime_sequential",
        propensity_floor=0.2,
        uncertainty_method="anytime_cs_martingale_v1",
    )
    serial_est = evaluate_off_policy(serial_proto, dataset, estimator="ipw")
    assert serial_est.status == "unsupported"
    assert "martingale_cs_invalid_for_temporal_dependence" in serial_est.reasons

    snips_cs = evaluate_off_policy(cs_proto, dataset, estimator="snips")
    assert snips_cs.status == "unsupported"
    assert "anytime_cs_unsupported_for_snips_ratio" in snips_cs.reasons


def test_matched_synthetic_experiment_recovers_value_and_preserves_fallback_when_insufficient() -> None:
    """Synthetic contextual logger recovers known value within CI and preserves fallback on weak signal."""
    rng = random.Random(202605)
    records: list[LoggedActionRecord] = []
    # Two equiprobable contexts; target prefers optimal arm in each context.
    # ctx-A: r(a0)=0.85, r(a1)=0.25, pi_e(a0)=0.9, pi_e(a1)=0.1 -> V(A)=0.79
    # ctx-B: r(a0)=0.20, r(a1)=0.80, pi_e(a0)=0.1, pi_e(a1)=0.9 -> V(B)=0.74
    # True V(pi_e) = 0.765.
    true_value = 0.765
    for idx in range(400):
        ctx = "ctx-A" if idx % 2 == 0 else "ctx-B"
        p_a0 = 0.5
        if rng.random() < p_a0:
            action = "a0"
            prop = 0.5
            target_p = 0.9 if ctx == "ctx-A" else 0.1
            p_rew = 0.85 if ctx == "ctx-A" else 0.20
            q_hat = 0.80 if ctx == "ctx-A" else 0.25
        else:
            action = "a1"
            prop = 0.5
            target_p = 0.1 if ctx == "ctx-A" else 0.9
            p_rew = 0.25 if ctx == "ctx-A" else 0.80
            q_hat = 0.30 if ctx == "ctx-A" else 0.75
        v_dm = (0.9 * 0.80 + 0.1 * 0.30) if ctx == "ctx-A" else (0.1 * 0.25 + 0.9 * 0.75)
        reward = 1.0 if rng.random() < p_rew else 0.0
        records.append(
            _record(
                f"syn-{idx}",
                context_id=ctx,
                offset_s=idx,
                action_id=action,
                propensity=prop,
                target_probability=target_p,
                reward=reward,
                direct_model_prediction=q_hat,
                target_direct_value=v_dm,
            )
        )
    dataset = OffPolicyDataset(schema_version=1, dataset_id="syn-400", data_fingerprint=DATA_FP, records=tuple(records))
    promo_proto = _protocol(
        propensity_floor=0.5,
        uncertainty_method="normal_wald_iid_v1",
        minimum_effective_sample_size=50.0,
        baseline_value=0.50,
        practical_effect=0.05,
    )
    dr_est = evaluate_off_policy(promo_proto, dataset, estimator="dr")
    assert dr_est.status == "supported"
    assert dr_est.disposition == "supported_promotable"
    assert dr_est.uncertainty is not None
    assert dr_est.uncertainty.lower is not None
    assert dr_est.uncertainty.upper is not None
    assert dr_est.uncertainty.lower <= true_value <= dr_est.uncertainty.upper

    # High baseline threshold preserves fallback (insufficient evidence).
    strict_proto = _protocol(
        propensity_floor=0.5,
        uncertainty_method="normal_wald_iid_v1",
        minimum_effective_sample_size=50.0,
        baseline_value=0.75,
        practical_effect=0.10,
    )
    strict_est = evaluate_off_policy(strict_proto, dataset, estimator="dr")
    assert strict_est.disposition == "supported_insufficient_evidence"


def test_missing_rewards_and_zero_rewards_stay_distinct_and_slate_metadata_retained() -> None:
    """Zero rewards remain observed while unavailable rewards preserve fallback and retain slate metadata."""
    records = (
        _record(
            "sl-0",
            offset_s=0,
            action_id="a0",
            position=0,
            slate_actions=("a0", "a1"),
            propensity=0.5,
            target_probability=0.5,
            reward=0.0,
            reward_status="observed",
            sampling_restriction="eligible_top2_only",
        ),
        _record(
            "sl-1",
            offset_s=1,
            action_id="a1",
            position=1,
            slate_actions=("a0", "a1"),
            propensity=0.5,
            target_probability=0.5,
            reward=None,
            reward_status="unavailable",
            sampling_restriction="eligible_top2_only",
        ),
        _record(
            "sl-2",
            offset_s=2,
            action_id="a0",
            position=0,
            slate_actions=("a0", "a1"),
            propensity=0.5,
            target_probability=0.5,
            reward=1.0,
            reward_status="observed",
            sampling_restriction="eligible_top2_only",
        ),
    )
    dataset = OffPolicyDataset(schema_version=1, dataset_id="slate-ds", data_fingerprint=DATA_FP, records=records)
    protocol = _protocol(
        lineage=_lineage(propensity_scope="whole_slate"),
        observation_mechanism="slate_position_logged",
        uncertainty_method="normal_wald_iid_v1",
        baseline_value=0.1,
    )
    est = evaluate_off_policy(protocol, dataset, estimator="ipw")
    assert est.status == "supported"
    assert est.support.observed_reward_records == 2
    assert est.support.missing_reward_records == 1
    assert math.isclose(est.point_estimate or 0.0, 0.5, rel_tol=0.0, abs_tol=1e-12)
    assert est.support.sampling_restrictions == ("eligible_top2_only",)
    assert est.disposition == "supported_insufficient_evidence"
    assert "missing_reward_observations_preserve_fallback" in est.reasons


def test_malformed_logs_unit_mismatch_and_future_version_reject() -> None:
    """Unit mismatches, out-of-range rewards, scope omissions and future versions raise ValueError."""
    bad_unit_ds = OffPolicyDataset(
        schema_version=1,
        dataset_id="bad-unit",
        data_fingerprint=DATA_FP,
        records=(_record("u0", reward_unit="ms"),),
    )
    proto = _protocol()
    with pytest.raises(ValueError, match="reward_unit"):
        evaluate_off_policy(proto, bad_unit_ds, estimator="ipw")

    oob_ds = OffPolicyDataset(
        schema_version=1,
        dataset_id="oob",
        data_fingerprint=DATA_FP,
        records=(_record("r0", reward=1.5),),
    )
    with pytest.raises(ValueError, match="above declared maximum"):
        evaluate_off_policy(proto, oob_ds, estimator="ipw")

    pos_proto = _protocol(lineage=_lineage(propensity_scope="item_position"))
    no_pos_ds = OffPolicyDataset(
        schema_version=1,
        dataset_id="no-pos",
        data_fingerprint=DATA_FP,
        records=(_record("p0", position=None),),
    )
    with pytest.raises(ValueError, match="missing position"):
        evaluate_off_policy(pos_proto, no_pos_ds, estimator="ipw")

    bad_payload = json.dumps({"schema_version": 2, "protocol_id": "future"})
    with pytest.raises(ValueError):
        OffPolicyProtocol.from_json(bad_payload)

    bad_dm_ds = OffPolicyDataset(
        schema_version=1,
        dataset_id="bad-dm",
        data_fingerprint=DATA_FP,
        records=(_record("dm0", direct_model_prediction=1.5, target_direct_value=0.5),),
    )
    with pytest.raises(ValueError, match="direct_model_prediction"):
        evaluate_off_policy(proto, bad_dm_ds, estimator="dr")


def test_estimator_aware_clipping_propensity_bounds_snips_eb_and_deterministic_support_regressions() -> None:
    """Regressions for signed-reward DR bounds, SNIPS ratio bounds/EB, violated floor and deterministic logs."""
    # 1. Signed rewards [-1, 1]: DR clipping & propensity bounds use span=2.0 and raw_weight_sum.
    signed_records = (
        _record(
            "sr0",
            offset_s=0,
            propensity=0.05,
            target_probability=0.5,
            reward=1.0,
            direct_model_prediction=-1.0,
            target_direct_value=0.0,
        ),
        _record(
            "sr1",
            offset_s=1,
            propensity=0.5,
            target_probability=0.5,
            reward=-1.0,
            direct_model_prediction=1.0,
            target_direct_value=0.0,
        ),
    )
    signed_ds = OffPolicyDataset(
        schema_version=1, dataset_id="signed-dr", data_fingerprint=DATA_FP, records=signed_records
    )
    signed_proto = _protocol(
        reward_spec=_reward_spec(minimum=-1.0, maximum=1.0),
        clip_threshold=5.0,
        lineage=_lineage(
            propensity_source="estimated_propensity",
            propensity_model=Reference(id="prop-est", version="1.0.0"),
            propensity_error_bound=0.2,
        ),
        uncertainty_method="normal_wald_iid_v1",
    )
    dr_signed = evaluate_off_policy(signed_proto, signed_ds, estimator="dr")
    # w_raw = (10.0, 1.0), clipped to (5.0, 1.0) -> excess_sum = 5.0, raw_sum = 11.0, span = 2.0.
    # DR clipping bound = (5.0 / 2) * 2.0 = 5.0; DR propensity bound = (0.2/0.8)*(11.0/2)*2.0 = 2.75.
    assert math.isclose(dr_signed.support.clipping_bias_bound or 0.0, 5.0, rel_tol=1e-12, abs_tol=1e-12)
    assert dr_signed.uncertainty is not None
    assert dr_signed.uncertainty.includes_clipping_bias is True
    assert dr_signed.uncertainty.includes_propensity_error is True
    assert (dr_signed.uncertainty.half_width or 0.0) >= 7.75

    # DM does not inherit weight-clipping or propensity-error bias.
    dm_signed = evaluate_off_policy(signed_proto, signed_ds, estimator="dm")
    assert dm_signed.support.clipping_bias_bound is None
    assert dm_signed.uncertainty is not None
    assert dm_signed.uncertainty.includes_clipping_bias is False
    assert dm_signed.uncertainty.includes_propensity_error is False

    # 2. SNIPS clipping & propensity bounds when mean_w < 1 (ratio scale-invariant).
    snips_records = (
        _record("sn0", offset_s=0, propensity=0.5, target_probability=0.1, reward=1.0),
        _record("sn1", offset_s=1, propensity=0.5, target_probability=0.05, reward=0.0),
    )
    snips_ds = OffPolicyDataset(
        schema_version=1, dataset_id="snips-small-w", data_fingerprint=DATA_FP, records=snips_records
    )
    snips_proto = _protocol(
        clip_threshold=0.1,
        lineage=_lineage(
            propensity_source="estimated_propensity",
            propensity_model=Reference(id="prop-est", version="1.0.0"),
            propensity_error_bound=0.2,
        ),
        uncertainty_method="normal_wald_iid_v1",
    )
    snips_est = evaluate_off_policy(snips_proto, snips_ds, estimator="snips")
    # w_raw = (0.2, 0.1), clipped = (0.1, 0.1) -> excess = 0.1, raw_sum = 0.3, span = 1.0 -> bound = 1/3.
    assert math.isclose(snips_est.support.clipping_bias_bound or 0.0, 1.0 / 3.0, rel_tol=1e-12, abs_tol=1e-12)
    assert snips_est.uncertainty is not None
    assert (snips_est.uncertainty.half_width or 0.0) >= (1.0 / 3.0) + 0.25

    # 3. SNIPS rejected under empirical_bernstein_fixed_v1.
    snips_eb_proto = _protocol(uncertainty_method="empirical_bernstein_fixed_v1")
    snips_eb = evaluate_off_policy(snips_eb_proto, snips_ds, estimator="snips")
    assert snips_eb.status == "unsupported"
    assert "empirical_bernstein_unsupported_for_snips_ratio" in snips_eb.reasons

    # 4. Violated propensity_floor without clipping rejects anytime CS and invalidates empirical Bernstein.
    floor_ds = OffPolicyDataset(
        schema_version=1,
        dataset_id="floor-violated",
        data_fingerprint=DATA_FP,
        records=(
            _record("f0", offset_s=0, propensity=0.05, target_probability=0.5, reward=1.0),
            _record("f1", offset_s=1, propensity=0.5, target_probability=0.5, reward=0.0),
        ),
    )
    floor_cs_proto = _protocol(
        propensity_floor=0.2,
        clip_threshold=None,
        logging_regime="adaptive_logged",
        temporal_dependence="martingale_adaptive",
        inspection_regime="anytime_sequential",
        uncertainty_method="anytime_cs_martingale_v1",
    )
    floor_cs = evaluate_off_policy(floor_cs_proto, floor_ds, estimator="ipw")
    assert floor_cs.status == "unsupported"
    assert "anytime_cs_requires_bounded_weighted_terms" in floor_cs.reasons

    floor_eb_proto = _protocol(
        propensity_floor=0.2,
        clip_threshold=None,
        uncertainty_method="empirical_bernstein_fixed_v1",
    )
    floor_eb = evaluate_off_policy(floor_eb_proto, floor_ds, estimator="ipw")
    assert floor_eb.uncertainty is not None
    assert floor_eb.uncertainty.valid_for_regime is False

    # 5. Deterministic log where only chosen actions (p=1.0) are logged, but target_probability < 1.0.
    det_only_chosen_ds = OffPolicyDataset(
        schema_version=1,
        dataset_id="det-chosen-only",
        data_fingerprint=DATA_FP,
        records=(
            _record("dc0", offset_s=0, propensity=1.0, target_probability=0.4, reward=1.0),
            _record("dc1", offset_s=1, propensity=1.0, target_probability=0.4, reward=0.8),
        ),
    )
    det_proto = _protocol(lineage=_lineage(propensity_source="deterministic_logged"))
    det_est = evaluate_off_policy(det_proto, det_only_chosen_ds, estimator="ipw")
    assert det_est.status == "unsupported"
    assert "deterministic_log_without_target_support" in det_est.reasons

    # Same p=1.0, target_probability < 1.0 contradiction under exact_logged also returns unsupported.
    exact_det_proto = _protocol(
        lineage=_lineage(propensity_source="exact_logged"),
        propensity_floor=1.0,
        direction="minimize",
        baseline_value=0.5,
    )
    exact_det_est = evaluate_off_policy(exact_det_proto, det_only_chosen_ds, estimator="ipw")
    assert exact_det_est.status == "unsupported"
    assert "zero_propensity_on_target_support" in exact_det_est.reasons

    # 6. Non-vacuous clipping with 0 observed clipped records (rare high-weight action absent) cannot promote.
    rare_records = tuple(
        _record(f"rc-{i}", offset_s=i, action_id="a0", propensity=0.999999, target_probability=0.1, reward=0.2)
        for i in range(50)
    )
    rare_ds = OffPolicyDataset(schema_version=1, dataset_id="rare-clip", data_fingerprint=DATA_FP, records=rare_records)
    rare_proto = _protocol(
        direction="minimize",
        clip_threshold=1.0,
        propensity_floor=1e-6,
        uncertainty_method="empirical_bernstein_fixed_v1",
        minimum_effective_sample_size=10.0,
        baseline_value=0.1,
        practical_effect=0.0,
    )
    rare_est = evaluate_off_policy(rare_proto, rare_ds, estimator="ipw")
    assert rare_est.status == "supported"
    assert rare_est.support.clipped_records == 0
    assert rare_est.disposition == "supported_approximate_no_promotion"
    assert "configured_clipping_population_bias_no_promotion" in rare_est.reasons

    # 7. Unimplemented objective_kind values return first-class unsupported.
    for obj_kind in ("treatment_effect_inference", "arm_identification"):
        obj_proto = _protocol(objective_kind=obj_kind)
        obj_est = evaluate_off_policy(obj_proto, rare_ds, estimator="ipw")
        assert obj_est.status == "unsupported"
        assert obj_est.disposition == "unsupported"
        assert "objective_kind_unsupported" in obj_est.reasons

    # 8. DR direct-model provenance gates: in_sample_fitted -> unsupported; unspecified -> no promotion.
    dr_records = (
        _record(
            "dp0",
            offset_s=0,
            propensity=0.5,
            target_probability=0.5,
            reward=1.0,
            direct_model_prediction=1.0,
            target_direct_value=0.5,
        ),
        _record(
            "dp1",
            offset_s=1,
            propensity=0.5,
            target_probability=0.5,
            reward=0.0,
            direct_model_prediction=0.0,
            target_direct_value=0.0,
        ),
    )
    dr_ds = OffPolicyDataset(schema_version=1, dataset_id="dr-prov", data_fingerprint=DATA_FP, records=dr_records)
    in_sample_proto = _protocol(
        lineage=_lineage(direct_model_provenance="in_sample_fitted"),
        uncertainty_method="normal_wald_iid_v1",
    )
    in_sample_est = evaluate_off_policy(in_sample_proto, dr_ds, estimator="dr")
    assert in_sample_est.status == "unsupported"
    assert "dr_in_sample_direct_model_unsupported" in in_sample_est.reasons

    unspec_proto = _protocol(
        lineage=_lineage(direct_model_provenance="unspecified"),
        direction="minimize",
        baseline_value=0.9,
        uncertainty_method="normal_wald_iid_v1",
    )
    unspec_est = evaluate_off_policy(unspec_proto, dr_ds, estimator="dr")
    assert unspec_est.status == "supported"
    assert unspec_est.disposition == "supported_approximate_no_promotion"
    assert "dr_direct_model_provenance_unspecified_no_promotion" in unspec_est.reasons

    cross_cs_proto = _protocol(
        lineage=_lineage(direct_model_provenance="cross_fitted"),
        logging_regime="adaptive_logged",
        temporal_dependence="martingale_adaptive",
        inspection_regime="anytime_sequential",
        propensity_floor=0.5,
        uncertainty_method="anytime_cs_martingale_v1",
    )
    cross_cs_est = evaluate_off_policy(cross_cs_proto, dr_ds, estimator="dr")
    assert cross_cs_est.status == "unsupported"
    assert "dr_cross_fitted_not_predictable_for_martingale_cs" in cross_cs_est.reasons

    cross_eb_proto = _protocol(
        lineage=_lineage(direct_model_provenance="cross_fitted"),
        propensity_floor=0.5,
        uncertainty_method="empirical_bernstein_fixed_v1",
    )
    cross_eb_est = evaluate_off_policy(cross_eb_proto, dr_ds, estimator="dr")
    assert cross_eb_est.status == "unsupported"
    assert "dr_cross_fitted_violates_iid_empirical_bernstein" in cross_eb_est.reasons

    cross_wald_proto = _protocol(
        lineage=_lineage(direct_model_provenance="cross_fitted"),
        direction="minimize",
        baseline_value=0.9,
        uncertainty_method="normal_wald_iid_v1",
    )
    cross_wald_est = evaluate_off_policy(cross_wald_proto, dr_ds, estimator="dr")
    assert cross_wald_est.status == "supported"
    assert cross_wald_est.disposition == "supported_approximate_no_promotion"
    assert "dr_cross_fitted_dependence_no_promotion" in cross_wald_est.reasons


class _StubExternalAdapter:
    """Minimal external OPE adapter stub for testing COLEMAN contract boundaries."""

    def __init__(
        self,
        *,
        version: str = "1.0.0",
        unit: str = "1",
        evaluated_at: dt.datetime = BASE_TS + dt.timedelta(seconds=60),
        point_estimate: float = 0.68,
    ) -> None:
        self._version = version
        self._unit = unit
        self._evaluated_at = evaluated_at
        self._point_estimate = point_estimate
        self.calls = 0

    @property
    def capability(self) -> AdapterCapability:
        return AdapterCapability(
            adapter=Reference(id="stub-obp-adapter", version="1.0.0"),
            package_version="0.5.5",
            supported_estimators=("ipw", "dr"),
            supported_logging_regimes=("stationary_randomized",),
            supported_temporal_dependence=("independent",),
            supported_inspection_regimes=("fixed_sample",),
            supported_propensity_scopes=("action",),
            supports_stateful_trajectories=False,
        )

    def estimate(
        self,
        protocol: OffPolicyProtocol,
        dataset: OffPolicyDataset,
        estimator: str,
    ) -> ExternalOPEOutput:
        self.calls += 1
        return ExternalOPEOutput(
            estimator=estimator,  # type: ignore[arg-type]
            point_estimate=self._point_estimate,
            reward_unit=self._unit,
            adapter_version=self._version,
            evaluated_at=self._evaluated_at,
        )


def test_external_adapter_enforces_protected_exposure_timing_unit_version_and_capability() -> None:
    """External adapters cannot bypass protected exposure or violate timing/unit/version/capability contracts."""
    records = (
        _record("e0", offset_s=0, action_id="a0", propensity=0.25, target_probability=0.6, reward=1.0),
        _record("e1", offset_s=10, action_id="a1", propensity=0.75, target_probability=0.4, reward=0.2),
        _record("e2", offset_s=20, action_id="a1", propensity=0.75, target_probability=0.4, reward=0.2),
        _record("e3", offset_s=30, action_id="a1", propensity=0.75, target_probability=0.4, reward=0.2),
    )
    dataset = OffPolicyDataset(schema_version=1, dataset_id="ext-ds", data_fingerprint=DATA_FP, records=records)
    protected_proto = _protocol(protected_holdout_id="holdout-v5-ope", uncertainty_method="normal_wald_iid_v1")
    adapter = _StubExternalAdapter()

    # Missing protected exposure attestation must reject immediately.
    with pytest.raises(ValueError, match="cannot bypass protected exposure"):
        execute_external_ope_adapter(adapter, protected_proto, dataset, "ipw")
    assert adapter.calls == 0

    attestation = ProtectedExposureAttestation(
        holdout_id="holdout-v5-ope",
        data_fingerprint=DATA_FP,
        frozen_evaluation_fingerprint=fingerprint({"frozen": "eval-1"}),
        access_receipt_fingerprint=fingerprint({"receipt": "acc-1"}),
        attested_at=BASE_TS + dt.timedelta(seconds=45),
    )
    result = execute_external_ope_adapter(adapter, protected_proto, dataset, "ipw", exposure_attestation=attestation)
    assert isinstance(result, ExternalAdapterResult)
    assert result.status == "supported"
    assert result.external_output is not None
    assert math.isclose(result.absolute_discrepancy or 0.0, 0.0, rel_tol=0.0, abs_tol=1e-12)
    assert adapter.calls == 1

    # Unsupported capability (snips not declared) returns unsupported without invoking adapter.
    cap_result = execute_external_ope_adapter(
        adapter, protected_proto, dataset, "snips", exposure_attestation=attestation
    )
    assert cap_result.status == "unsupported"
    assert "adapter_estimator_unsupported" in cap_result.reasons
    assert adapter.calls == 1

    # Timing violation (evaluated_at before attested_at) raises ValueError.
    backdated = _StubExternalAdapter(evaluated_at=BASE_TS + dt.timedelta(seconds=35))
    with pytest.raises(ValueError, match="precede protected exposure attestation"):
        execute_external_ope_adapter(backdated, protected_proto, dataset, "ipw", exposure_attestation=attestation)

    # Unit mismatch and version mismatch raise ValueError.
    wrong_unit = _StubExternalAdapter(unit="usd")
    with pytest.raises(ValueError, match="reward_unit"):
        execute_external_ope_adapter(wrong_unit, protected_proto, dataset, "ipw", exposure_attestation=attestation)

    wrong_ver = _StubExternalAdapter(version="9.9.9")
    with pytest.raises(ValueError, match="output version"):
        execute_external_ope_adapter(wrong_ver, protected_proto, dataset, "ipw", exposure_attestation=attestation)


def test_golden_fixture_round_trip_and_deterministic_fingerprint() -> None:
    """Versioned golden fixture round-trips deterministically with exact fingerprint stability."""
    payload = GOLDEN_FIXTURE.read_text(encoding="utf-8")
    loaded = OffPolicyComparisonReport.from_json(payload)
    assert loaded.schema_version == 1
    assert loaded.to_json() == payload.strip()
    assert len(loaded.estimates) == 3
    assert loaded.estimates[0].estimator == "ipw"
    assert loaded.estimates[1].estimator == "snips"
    assert loaded.estimates[2].estimator == "dr"


def test_cold_import_boundary_and_offline_installed_wheel_outside_checkout(tmp_path: Path) -> None:
    """Cold import stays pure and noneditable installed wheel executes outside checkout without mocks."""
    blocked = (
        "numpy",
        "scipy",
        "polars",
        "pyarrow",
        "duckdb",
        "sqlite3",
        "obp",
        "vowpalwabbit",
        "coleman.application",
        "coleman.cli",
        "coleman.runner",
        "coleman.native",
        "coleman.workflows",
    )
    cold_code = (
        "import importlib, importlib.abc, json, sys\n"
        "sys.path[:0] = json.loads(sys.argv[1])\n"
        "blocked = tuple(json.loads(sys.argv[2]))\n"
        "class Guard(importlib.abc.MetaPathFinder):\n"
        " def find_spec(self, name, path=None, target=None):\n"
        "  if any(name == b or name.startswith(b + '.') for b in blocked):\n"
        "   raise AssertionError('Blocked import: ' + name)\n"
        "sys.meta_path.insert(0, Guard())\n"
        "m = importlib.import_module('coleman.evaluation.off_policy')\n"
        "_ = m.evaluate_off_policy\n"
        "_ = m.execute_external_ope_adapter\n"
        "print('OK')\n"
    )
    sites = sorted({sysconfig.get_paths()[name] for name in ("purelib", "platlib")})
    cold = subprocess.run(
        [sys.executable, "-I", "-S", "-B", "-c", cold_code, json.dumps([str(ROOT), *sites]), json.dumps(blocked)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert cold.returncode == 0, cold.stdout + cold.stderr
    assert cold.stdout.strip() == "OK"

    # Build noneditable wheel offline and run real evaluation outside the checkout.
    dist_dir = tmp_path / "dist"
    venv_dir = tmp_path / "venv"
    build = subprocess.run(
        ["uv", "build", "--offline", "--no-build-isolation", "--wheel", "--out-dir", str(dist_dir)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert build.returncode == 0, build.stdout + build.stderr
    wheels = list(dist_dir.glob("coleman-*.whl"))
    assert len(wheels) == 1

    venv_cmd = subprocess.run(
        ["uv", "venv", "--python", sys.executable, str(venv_dir)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert venv_cmd.returncode == 0, venv_cmd.stdout + venv_cmd.stderr
    venv_python = venv_dir / "bin" / "python"
    install = subprocess.run(
        ["uv", "pip", "install", "--python", str(venv_python), "--offline", "--no-index", "--no-deps", str(wheels[0])],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert install.returncode == 0, install.stdout + install.stderr

    smoke_code = (
        "import datetime as dt, json, sys; "
        "sys.path.extend(json.loads(sys.argv[1])); "
        "from coleman.core.identity import Reference; "
        "from coleman.core.numeric import ScalarSpec; "
        "from coleman.core.primitives import fingerprint; "
        "from coleman.core.units import UnitSemantics; "
        "from coleman.evaluation.off_policy import ("
        " LoggedActionRecord, OffPolicyDataset, OffPolicyProtocol, PropensityLineage, evaluate_off_policy); "
        "ts = dt.datetime(2026, 5, 1, 12, 0, tzinfo=dt.UTC); "
        "proto = OffPolicyProtocol("
        " schema_version=1, protocol_id='wheel-ope', "
        " reward_spec=ScalarSpec(dimension=Reference(id='r', version='1.0.0'), role='reward', "
        "  semantics=UnitSemantics(unit='1', meaning='r'), minimum=0.0, maximum=1.0), "
        " lineage=PropensityLineage(behavior_policy=Reference(id='b', version='1.0.0'), "
        "  target_policy=Reference(id='t', version='1.0.0'), propensity_source='exact_logged', "
        "  propensity_scope='action'), "
        " observation_mechanism='realized_chosen_only', logging_regime='stationary_randomized', "
        " identification_basis='randomized_logged_propensity', overlap_declared=True, propensity_floor=0.25, "
        " temporal_dependence='independent', inspection_regime='fixed_sample', "
        " trajectory_coupling='contextual_one_step', uncertainty_method='normal_wald_iid_v1'); "
        "ds = OffPolicyDataset(schema_version=1, dataset_id='w', data_fingerprint=fingerprint({'w': 1}), records=("
        " LoggedActionRecord(observation_id='1', context_id='c', timestamp=ts, action_id='a0', propensity=0.25, "
        "  target_probability=0.6, reward=1.0, reward_status='observed', reward_unit='1'), "
        " LoggedActionRecord(observation_id='2', context_id='c', timestamp=ts, action_id='a1', propensity=0.75, "
        "  target_probability=0.4, reward=0.2, reward_status='observed', reward_unit='1'), "
        " LoggedActionRecord(observation_id='3', context_id='c', timestamp=ts, action_id='a1', propensity=0.75, "
        "  target_probability=0.4, reward=0.2, reward_status='observed', reward_unit='1'), "
        " LoggedActionRecord(observation_id='4', context_id='c', timestamp=ts, action_id='a1', propensity=0.75, "
        "  target_probability=0.4, reward=0.2, reward_status='observed', reward_unit='1'))); "
        "est = evaluate_off_policy(proto, ds, estimator='ipw'); "
        "assert est.status == 'supported'; "
        "assert abs((est.point_estimate or 0.0) - 0.68) < 1e-12; "
        "print('WHEEL_OK')"
    )
    smoke = subprocess.run(
        [str(venv_python), "-c", smoke_code, json.dumps(sites)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert smoke.returncode == 0, smoke.stdout + smoke.stderr
    assert smoke.stdout.strip() == "WHEEL_OK"
