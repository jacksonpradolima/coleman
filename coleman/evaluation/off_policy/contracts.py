"""Versioned off-policy evaluation contracts with support, lineage and regime limits."""

from __future__ import annotations

import math
from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from coleman.core.base import CoreContract, CoreImmutable
from coleman.core.identity import Reference
from coleman.core.numeric import Binary64, ScalarSpec, ScalarStatus
from coleman.core.primitives import Fingerprint, Identifier
from coleman.core.temporal import Timestamp

EstimatorKind = Literal["ipw", "snips", "dr", "dm"]
PropensityScope = Literal["action", "item_position", "whole_slate"]
PropensitySource = Literal["exact_logged", "estimated_propensity", "deterministic_logged"]
DirectModelProvenance = Literal["unspecified", "independent_pre_outcome", "cross_fitted", "in_sample_fitted"]
ObservationMechanism = Literal["realized_chosen_only", "simulated_chosen_only", "slate_position_logged"]
LoggingRegime = Literal["stationary_randomized", "adaptive_logged", "observational_conditional"]
TemporalDependence = Literal["independent", "martingale_adaptive", "serial_dependent", "clustered"]
InspectionRegime = Literal["fixed_sample", "anytime_sequential"]
TrajectoryCoupling = Literal["contextual_one_step", "stateful_feedback_coupled"]
IdentificationBasis = Literal[
    "randomized_logged_propensity",
    "conditional_ignorability_declared",
    "unverified_propensity_model",
]
UncertaintyMethod = Literal[
    "none",
    "normal_wald_iid_v1",
    "empirical_bernstein_fixed_v1",
    "anytime_cs_martingale_v1",
]
ObjectiveKind = Literal["policy_value_estimation", "arm_identification", "treatment_effect_inference"]
OffPolicyStatus = Literal["supported", "unsupported"]
OffPolicyDisposition = Literal[
    "supported_promotable",
    "supported_insufficient_evidence",
    "supported_approximate_no_promotion",
    "unsupported",
]


class PropensityLineage(CoreImmutable):
    """Bind behavior, target and optional propensity model versions explicitly.

    Attributes
    ----------
    behavior_policy : Reference
        Versioned identity of the logging policy that produced observed actions.
    target_policy : Reference
        Versioned identity of the candidate target policy being evaluated.
    propensity_model : Reference or None, optional
        Versioned propensity estimator identity when ``propensity_source`` is
        ``estimated_propensity``; must be null for exact or deterministic logs.
    propensity_source : {'exact_logged', 'estimated_propensity', 'deterministic_logged'}
        Provenance of logged action probabilities.
    propensity_scope : {'action', 'item_position', 'whole_slate'}
        Granularity at which logged propensities were recorded.
    propensity_error_bound : float or None, optional
        Optional worst-case relative propensity error bound in ``[0, 1)`` for
        estimated propensities. Null retains unquantified approximation risk.
    direct_model_provenance : DirectModelProvenance, optional
        Provenance of direct-model predictions used by DR (``unspecified``,
        ``independent_pre_outcome``, ``cross_fitted`` or ``in_sample_fitted``).
        Defaults to ``'unspecified'``, which blocks DR promotion.
    """

    behavior_policy: Reference
    target_policy: Reference
    propensity_model: Reference | None = None
    propensity_source: PropensitySource
    propensity_scope: PropensityScope
    propensity_error_bound: Annotated[Binary64, Field(ge=0.0, lt=1.0)] | None = None
    direct_model_provenance: DirectModelProvenance = "unspecified"

    @model_validator(mode="after")
    def _validate_lineage(self) -> Self:
        """Enforce explicit propensity model lineage for estimated propensities."""
        if self.propensity_source == "estimated_propensity":
            if self.propensity_model is None:
                raise ValueError("Estimated propensities require an explicit propensity_model Reference")
        else:
            if self.propensity_model is not None:
                raise ValueError("propensity_model must be null unless propensity_source is estimated_propensity")
            if self.propensity_error_bound is not None:
                raise ValueError("propensity_error_bound applies only to estimated_propensity")
        return self


class OffPolicyProtocol(CoreContract):
    """Freeze identification, support, regime and uncertainty rules before evaluation.

    Attributes
    ----------
    protocol_id : str
        Stable protocol identifier.
    objective_kind : {'policy_value_estimation', 'arm_identification', 'treatment_effect_inference'}
        Separates policy value estimation from arm identification and effect inference.
    direction : {'maximize', 'minimize'}
        Optimization direction of the reward or loss quantity.
    reward_spec : ScalarSpec
        Explicit unit, role and optional inclusive bounds ``[minimum, maximum]``.
    lineage : PropensityLineage
        Behavior policy, target policy and propensity provenance.
    observation_mechanism : {'realized_chosen_only', 'simulated_chosen_only', 'slate_position_logged'}
        Declares whether outcomes are realized or simulated chosen-only observations.
    logging_regime : {'stationary_randomized', 'adaptive_logged', 'observational_conditional'}
        Data-collection mechanism.
    identification_basis : IdentificationBasis
        Explicit causal identification basis; an estimated propensity alone does
        not establish identification.
    overlap_declared : bool
        Explicit caller declaration of whether positivity/overlap holds on the
        target policy support.
    propensity_floor : float or None, optional
        Optional declared positive lower bound on behavior propensities in ``(0, 1]``.
    temporal_dependence : {'independent', 'martingale_adaptive', 'serial_dependent', 'clustered'}
        Dependence structure across logged observations.
    inspection_regime : {'fixed_sample', 'anytime_sequential'}
        Declares fixed-horizon versus repeated sequential monitoring.
    trajectory_coupling : {'contextual_one_step', 'stateful_feedback_coupled'}
        Distinguishes contextual one-step evaluation from stateful feedback-coupled
        trajectories where one-step importance weighting is invalid.
    uncertainty_method : {'none', 'normal_wald_iid_v1', 'empirical_bernstein_fixed_v1', 'anytime_cs_martingale_v1'}
        Requested uncertainty quantification procedure.
    alpha : float, optional
        Significance level in ``(0, 1)``, default ``0.05``.
    clip_threshold : float or None, optional
        Optional positive upper cap on importance weights ``pi_e(a|x) / p(a|x)``.
    minimum_effective_sample_size : float, optional
        Minimum Kish effective sample size required for promotion eligibility.
    baseline_value : float or None, optional
        Optional reference baseline value in ``reward_spec`` units for promotion checks.
    practical_effect : float, optional
        Nonnegative practical improvement threshold above ``baseline_value``.
    protected_holdout_id : str or None, optional
        Optional protected holdout identifier binding external adapter exposure checks.
    """

    protocol_id: Identifier
    objective_kind: ObjectiveKind = "policy_value_estimation"
    direction: Literal["maximize", "minimize"] = "maximize"
    reward_spec: ScalarSpec
    lineage: PropensityLineage
    observation_mechanism: ObservationMechanism
    logging_regime: LoggingRegime
    identification_basis: IdentificationBasis
    overlap_declared: Annotated[bool, Field(strict=True)]
    propensity_floor: Annotated[Binary64, Field(gt=0.0, le=1.0)] | None = None
    temporal_dependence: TemporalDependence
    inspection_regime: InspectionRegime
    trajectory_coupling: TrajectoryCoupling
    uncertainty_method: UncertaintyMethod = "empirical_bernstein_fixed_v1"
    alpha: Annotated[Binary64, Field(gt=0.0, lt=1.0)] = 0.05
    clip_threshold: Annotated[Binary64, Field(gt=0.0)] | None = None
    minimum_effective_sample_size: Annotated[Binary64, Field(ge=1.0)] = 20.0
    baseline_value: Binary64 | None = None
    practical_effect: Annotated[Binary64, Field(ge=0.0)] = 0.0
    protected_holdout_id: Identifier | None = None

    @model_validator(mode="after")
    def _validate_protocol(self) -> Self:
        """Check reward role and ordered bounds without coercing regimes."""
        if self.reward_spec.role not in {"reward", "objective", "loss"}:
            raise ValueError("OffPolicyProtocol reward_spec role must be reward, objective or loss")
        if (
            self.reward_spec.minimum is not None
            and self.reward_spec.maximum is not None
            and self.reward_spec.minimum >= self.reward_spec.maximum
        ):
            raise ValueError("OffPolicyProtocol reward_spec requires minimum < maximum")
        return self


class LoggedActionRecord(CoreImmutable):
    """One logged discrete or contextual decision with explicit support and missingness.

    Attributes
    ----------
    observation_id : str
        Unique record identifier within its dataset.
    context_id : str
        Opaque context group or decision opportunity identifier.
    timestamp : datetime
        Timezone-aware decision timestamp.
    action_id : str
        Executed action identifier.
    position : int or None, optional
        Zero-based slot position for item-position or slate-logged records.
    slate_actions : tuple of str or None, optional
        Ordered unique action slate when logging whole-slate or position records.
    propensity : float
        Logged behavior probability in ``[0, 1]``. Zero is accepted at schema
        level so support audits report deficient support explicitly.
    target_probability : float
        Target policy probability ``pi_e(a|x)`` in ``[0, 1]``.
    reward : float or None, optional
        Observed scalar outcome in ``reward_unit``; null when unavailable.
    reward_status : {'observed', 'unknown', 'unavailable', 'not_applicable'}
        Explicit missingness status; zero reward remains ``observed``.
    reward_unit : str
        Unit identifier matched against ``OffPolicyProtocol.reward_spec.semantics.unit``.
    direct_model_prediction : float or None, optional
        Outcome model prediction ``q_hat(x, a)`` for the logged action (used by DR).
    target_direct_value : float or None, optional
        Expected outcome model value ``sum_a' pi_e(a'|x) q_hat(x, a')`` (used by DM/DR).
    origin : {'realized', 'synthetic'}, optional
        Separates realized outcomes from synthetic simulated outcomes.
    sampling_restriction : str or None, optional
        Optional declared eligibility or sampling restriction tag retained in diagnostics.
    """

    observation_id: Identifier
    context_id: Identifier
    timestamp: Timestamp
    action_id: Identifier
    position: Annotated[int, Field(strict=True, ge=0)] | None = None
    slate_actions: tuple[Identifier, ...] | None = None
    propensity: Annotated[Binary64, Field(ge=0.0, le=1.0)]
    target_probability: Annotated[Binary64, Field(ge=0.0, le=1.0)]
    reward: Binary64 | None = None
    reward_status: ScalarStatus = "observed"
    reward_unit: Identifier
    direct_model_prediction: Binary64 | None = None
    target_direct_value: Binary64 | None = None
    origin: Literal["realized", "synthetic"] = "realized"
    sampling_restriction: Identifier | None = None

    @model_validator(mode="after")
    def _validate_record(self) -> Self:
        """Preserve missingness semantics and slate structural integrity."""
        observed = self.reward_status == "observed"
        if observed != (self.reward is not None):
            raise ValueError("LoggedActionRecord reward must be present if and only if reward_status is observed")
        if self.slate_actions is not None:
            if not self.slate_actions or len(set(self.slate_actions)) != len(self.slate_actions):
                raise ValueError("slate_actions must be nonempty with unique action identifiers")
            if self.action_id not in self.slate_actions:
                raise ValueError("action_id must appear in slate_actions when slate_actions is provided")
            if self.position is not None and self.position >= len(self.slate_actions):
                raise ValueError("position must be within slate_actions bounds")
        return self


class OffPolicyDataset(CoreContract):
    """Immutable collection of logged action records with unique observation IDs.

    Attributes
    ----------
    dataset_id : str
        Stable dataset identifier.
    data_fingerprint : str
        Content fingerprint of the upstream logged dataset.
    records : tuple of LoggedActionRecord
        Nonempty sequence of logged observations.
    """

    dataset_id: Identifier
    data_fingerprint: Fingerprint
    records: Annotated[tuple[LoggedActionRecord, ...], Field(min_length=1)]

    @model_validator(mode="after")
    def _unique_observations(self) -> Self:
        """Reject duplicate observation identifiers instead of silently merging."""
        ids = [record.observation_id for record in self.records]
        if len(ids) != len(set(ids)):
            raise ValueError("OffPolicyDataset contains duplicate observation_id values")
        return self


class SupportDiagnostics(CoreImmutable):
    """Explicit support, clipping, effective sample size and restriction diagnostics.

    Attributes
    ----------
    total_records, observed_reward_records, missing_reward_records : int
        Total records and observed versus missing reward counts.
    zero_propensity_records, target_supported_zero_propensity_records, below_floor_records : int
        Zero-propensity counts and records below the declared propensity floor.
    clipped_records : int
        Count of records whose importance weight exceeded ``clip_threshold``.
    min_propensity, min_positive_propensity : float or None
        Minimum logged propensity overall and among strictly positive propensities.
    max_unclipped_weight, max_effective_weight : float or None
        Largest unclipped and post-clipping importance weights.
    weight_sum, effective_sample_size, effective_sample_ratio : float
        Total effective weight, Kish effective sample size and ESS/n ratio.
    clipping_bias_bound : float or None
        Conservative upper bound on worst-case clipping bias when outcome bounds
        are declared; null when clipping is inactive or outcome bounds are unknown.
    sampling_restrictions : tuple of str
        Sorted unique sampling restriction identifiers retained from the logs.
    """

    total_records: Annotated[int, Field(strict=True, ge=1)]
    observed_reward_records: Annotated[int, Field(strict=True, ge=0)]
    missing_reward_records: Annotated[int, Field(strict=True, ge=0)]
    zero_propensity_records: Annotated[int, Field(strict=True, ge=0)]
    target_supported_zero_propensity_records: Annotated[int, Field(strict=True, ge=0)]
    below_floor_records: Annotated[int, Field(strict=True, ge=0)]
    clipped_records: Annotated[int, Field(strict=True, ge=0)]
    min_propensity: Binary64 | None = None
    min_positive_propensity: Binary64 | None = None
    max_unclipped_weight: Binary64 | None = None
    max_effective_weight: Binary64 | None = None
    weight_sum: Annotated[Binary64, Field(ge=0.0)]
    effective_sample_size: Annotated[Binary64, Field(ge=0.0)]
    effective_sample_ratio: Annotated[Binary64, Field(ge=0.0)]
    clipping_bias_bound: Annotated[Binary64, Field(ge=0.0)] | None = None
    sampling_restrictions: tuple[Identifier, ...] = ()


class UncertaintyInterval(CoreImmutable):
    """Explicit uncertainty interval with regime validity and bias accounting.

    Attributes
    ----------
    method : UncertaintyMethod
        Procedure used to construct the interval.
    alpha : float
        Nominal error level in ``(0, 1)``.
    lower, upper, half_width, standard_error : float or None
        Interval endpoints, half-width and estimated standard error in reward units.
    includes_clipping_bias, includes_propensity_error : bool
        Whether clipping bias and propensity error bounds are folded into the interval.
    time_uniform : bool
        True only for anytime-valid confidence sequences.
    valid_for_regime : bool
        True only when the procedure matches the declared logging, dependence
        and inspection regimes.
    note : str
        Human-readable summary of interval assumptions or unavailability.
    """

    method: UncertaintyMethod
    alpha: Annotated[Binary64, Field(gt=0.0, lt=1.0)]
    lower: Binary64 | None = None
    upper: Binary64 | None = None
    half_width: Annotated[Binary64, Field(ge=0.0)] | None = None
    standard_error: Annotated[Binary64, Field(ge=0.0)] | None = None
    includes_clipping_bias: Annotated[bool, Field(strict=True)] = False
    includes_propensity_error: Annotated[bool, Field(strict=True)] = False
    time_uniform: Annotated[bool, Field(strict=True)] = False
    valid_for_regime: Annotated[bool, Field(strict=True)] = False
    note: str

    @model_validator(mode="after")
    def _validate_bounds(self) -> Self:
        """Require paired finite endpoints with lower <= upper when present."""
        if (self.lower is None) != (self.upper is None):
            raise ValueError("UncertaintyInterval lower and upper must both be present or both be null")
        if (
            self.lower is not None
            and self.upper is not None
            and self.lower > self.upper
            and not math.isclose(self.lower, self.upper, rel_tol=0.0, abs_tol=1e-12)
        ):
            raise ValueError("UncertaintyInterval lower cannot exceed upper")
        return self


class OffPolicyEstimate(CoreContract):
    """Versioned off-policy evaluation outcome with first-class unsupported status.

    Attributes
    ----------
    estimator : {'ipw', 'snips', 'dr', 'dm'}
        Selected estimator.
    protocol_id, dataset_id : str
        Identifiers of the evaluated protocol and dataset.
    protocol_fingerprint, data_fingerprint : str
        Canonical content digests of protocol and dataset.
    lineage : PropensityLineage
        Retained behavior, target and propensity model version lineage.
    status : {'supported', 'unsupported'}
        First-class qualification status.
    disposition : OffPolicyDisposition
        Conservative decision disposition; fallback is preserved unless all
        support, regime, ESS and statistical thresholds pass.
    reasons : tuple of str
        Ordered machine-readable reasons explaining the status and disposition.
    point_estimate : float or None
        Estimated policy value in ``reward_unit``, or null when unsupported.
    reward_unit : str
        Unit of ``point_estimate`` and ``uncertainty``.
    support : SupportDiagnostics
        Support, clipping, ESS and sampling restriction diagnostics.
    uncertainty : UncertaintyInterval or None
        Uncertainty summary when requested and computable.
    propensity_uncertainty_retained : bool
        True when propensities are estimated rather than exact logged probabilities.
    """

    estimator: EstimatorKind
    protocol_id: Identifier
    dataset_id: Identifier
    protocol_fingerprint: Fingerprint
    data_fingerprint: Fingerprint
    lineage: PropensityLineage
    status: OffPolicyStatus
    disposition: OffPolicyDisposition
    reasons: tuple[str, ...]
    point_estimate: Binary64 | None
    reward_unit: Identifier
    support: SupportDiagnostics
    uncertainty: UncertaintyInterval | None = None
    propensity_uncertainty_retained: Annotated[bool, Field(strict=True)] = False


class OffPolicyComparisonReport(CoreContract):
    """Side-by-side off-policy estimates for one frozen protocol and dataset.

    Attributes
    ----------
    protocol_id, dataset_id : str
        Shared protocol and dataset identifiers.
    protocol_fingerprint, data_fingerprint : str
        Canonical digests binding every estimate to the same inputs.
    estimates : tuple of OffPolicyEstimate
        One estimate per requested estimator.
    """

    protocol_id: Identifier
    dataset_id: Identifier
    protocol_fingerprint: Fingerprint
    data_fingerprint: Fingerprint
    estimates: Annotated[tuple[OffPolicyEstimate, ...], Field(min_length=1)]
