"""Versioned contracts for context-conditioned learning and chronological features.

Enforces explicit feature semantics, units, missingness states, effective
availability cutoffs, and feedback-support boundaries before any conditional
learner or contextual bandit adapter fits parameters. Rejects whole-sample
scaling, retrospective regime labels, post-decision features, and complete
response panels masquerading as genuine selected-action bandit feedback.

No I/O, clock, RNG, storage, CLI, or optional backend is accessed here.
"""

from __future__ import annotations

from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from coleman.core.actions import Weight
from coleman.core.base import CoreContract, CoreImmutable
from coleman.core.identity import Reference, ordered_references
from coleman.core.numeric import Binary64
from coleman.core.primitives import Fingerprint, Identifier
from coleman.core.temporal import Timestamp
from coleman.core.units import UnitSemantics
from coleman.objectives.bindings import DefinitionLineage

FeatureOrigin = Literal[
    "pre_decision_observable",
    "retrospective_regime_label",
    "post_decision_outcome",
]
ScalingMode = Literal[
    "raw",
    "causal_online_standardize",
    "whole_sample_standardize",
]
MissingnessPolicy = Literal[
    "explicit_indicator_and_zero_centered",
    "reject_missing",
]
FeatureStatus = Literal["observed", "unknown", "unavailable", "not_applicable"]
FeedbackMode = Literal["full_information", "selected_action_bandit"]
ParameterSharing = Literal[
    "per_action_disjoint",
    "shared_action_features",
    "unconditional_intercept_only",
]
PredictiveLoss = Literal["squared_error_bounded_01", "logistic_log_loss_01"]
FeedbackStatus = Literal["observed", "unobserved", "unavailable"]
EvidenceDisposition = Literal[
    "context_improved",
    "no_skill_or_degraded",
    "insufficient_evidence",
]

MAX_FEATURES = 64
MAX_ACTIONS = 128
MAX_STEPS = 65_536
Count = Annotated[int, Field(strict=True, ge=0, le=MAX_STEPS)]
OpCount = Annotated[int, Field(strict=True, ge=0)]

_ORIGIN_PRE_DECISION = "pre_decision_observable"
_STATUS_OBSERVED = "observed"
_MODE_BANDIT = "selected_action_bandit"
_MODE_FULL = "full_information"
_LOSS_SQUARED_01 = "squared_error_bounded_01"


def _ref_key(ref: Reference) -> tuple[str, str]:
    """Return canonical ``(id, version)`` key for a versioned reference."""
    return (ref.id, ref.version)


class ContextFeatureSpec(CoreContract):
    """Declare one admissible pre-decision context feature and its semantics.

    Attributes
    ----------
    feature : Reference
        Stable versioned feature identifier.
    unit_semantics : UnitSemantics
        Exact unit and semantic meaning of the feature values.
    origin : {'pre_decision_observable', 'retrospective_regime_label', 'post_decision_outcome'}
        Provenance class of the feature. Only ``'pre_decision_observable'`` is
        admissible; retrospective regime labels and post-decision outcomes are
        rejected at validation time.
    missingness_policy : {'explicit_indicator_and_zero_centered', 'reject_missing'}
        How typed missing statuses (``unknown``, ``unavailable``,
        ``not_applicable``) are encoded without silent zero imputation.
    allow_negative : bool, optional
        Whether negative numeric values are permitted for this feature.
        Default is True.

    Raises
    ------
    ValueError
        If ``origin`` is not ``'pre_decision_observable'``.
    """

    feature: Reference
    unit_semantics: UnitSemantics
    origin: FeatureOrigin = "pre_decision_observable"
    missingness_policy: MissingnessPolicy = "explicit_indicator_and_zero_centered"
    allow_negative: Annotated[bool, Field(strict=True)] = True

    @model_validator(mode="after")
    def _reject_leaky_origin(self) -> Self:
        """Reject retrospective regime labels and post-decision features."""
        if self.origin != _ORIGIN_PRE_DECISION:
            raise ValueError(
                f"Feature {self.feature.id!r} has inadmissible origin {self.origin!r}; "
                "retrospective regime labels and post-decision outcomes are rejected"
            )
        return self


class ContextFeatureValue(CoreImmutable):
    """One timestamped, unit-typed feature observation with explicit missingness.

    Attributes
    ----------
    feature : Reference
        Versioned feature identifier matching a declared ``ContextFeatureSpec``.
    unit_semantics : UnitSemantics
        Exact unit and meaning carried by this value.
    status : {'observed', 'unknown', 'unavailable', 'not_applicable'}
        Explicit missingness state. Never conflated with numeric zero.
    value : float or None, optional
        Finite binary64 value when ``status == 'observed'``; must be ``None``
        for all non-observed statuses.
    source_available_at : Timestamp
        Instant when the upstream source made this feature value available.
    received_at : Timestamp
        First local receipt instant; cannot precede ``source_available_at``.

    Raises
    ------
    ValueError
        If ``received_at < source_available_at`` or if ``status`` and ``value``
        disagree.
    """

    feature: Reference
    unit_semantics: UnitSemantics
    status: FeatureStatus
    value: Binary64 | None = None
    source_available_at: Timestamp
    received_at: Timestamp

    @model_validator(mode="after")
    def _validate_value_and_receipt(self) -> Self:
        """Enforce receipt chronology and typed missingness consistency."""
        if self.received_at < self.source_available_at:
            raise ValueError("Feature receipt timestamp cannot precede source availability")
        if self.status == _STATUS_OBSERVED and self.value is None:
            raise ValueError("Observed feature status requires a finite numeric value")
        if self.status != _STATUS_OBSERVED and self.value is not None:
            raise ValueError("Non-observed feature status must have value=None")
        return self

    @property
    def effective_available_at(self) -> Timestamp:
        """Return effective availability as the later of source and receipt times.

        Returns
        -------
        Timestamp
            Effective causal availability timestamp for cutoff gating.
        """
        return max(self.source_available_at, self.received_at)


class ContextSnapshot(CoreContract):
    """Point-in-time feature vector visible at a single decision cutoff.

    Attributes
    ----------
    snapshot_id : Reference
        Stable versioned identifier for this context snapshot.
    decision_cutoff : Timestamp
        Decision instant; every feature's ``effective_available_at`` must be
        ``<= decision_cutoff``.
    features : tuple of ContextFeatureValue
        Unique feature entries canonicalized by ``(feature.id, feature.version)``.

    Raises
    ------
    ValueError
        If duplicate feature references exist or any feature becomes
        effectively available after ``decision_cutoff``.
    """

    snapshot_id: Reference
    decision_cutoff: Timestamp
    features: Annotated[tuple[ContextFeatureValue, ...], Field(max_length=MAX_FEATURES)]

    @model_validator(mode="after")
    def _validate_chronology(self) -> Self:
        """Reject duplicate features and any future-leaking feature timestamps."""
        keys = [_ref_key(item.feature) for item in self.features]
        if len(keys) != len(set(keys)):
            raise ValueError("ContextSnapshot must contain at most one value per versioned feature")
        for item in self.features:
            if item.effective_available_at > self.decision_cutoff:
                raise ValueError(
                    f"Feature {item.feature.id!r} effective availability "
                    f"({item.effective_available_at.isoformat()}) exceeds "
                    f"decision cutoff ({self.decision_cutoff.isoformat()})"
                )
        ordered = tuple(sorted(self.features, key=lambda item: _ref_key(item.feature)))
        object.__setattr__(self, "features", ordered)
        return self


class ContextHypothesis(CoreContract):
    """Predeclared public context hypothesis and modeling boundary.

    Attributes
    ----------
    hypothesis : Reference
        Stable versioned identifier for this public context hypothesis.
    lineage : DefinitionLineage
        Provenance metadata for the hypothesis definition.
    statement : Identifier
        Concise predeclared hypothesis tag (e.g., ``'ci-queue-depth-reduces-latency-loss'``).
    feature_specs : tuple of ContextFeatureSpec
        Declared admissible pre-decision features, canonicalized by reference.
    scaling_mode : {'raw', 'causal_online_standardize', 'whole_sample_standardize'}
        Feature scaling discipline. ``'whole_sample_standardize'`` is rejected.
    predictive_loss : {'squared_error_bounded_01', 'logistic_log_loss_01'}
        Declared predictive loss function.
    feedback_mode : {'full_information', 'selected_action_bandit'}
        Whether all actions' losses are observed or only the executed action's
        loss with logged propensity is observed.
    parameter_sharing : {'per_action_disjoint', 'shared_action_features', 'unconditional_intercept_only'}
        Explicit parameter-sharing assumption across actions.
    action_space : tuple of Reference
        At least two unique versioned actions, canonicalized by reference.
    outcome_semantics : UnitSemantics
        Exact unit and semantic meaning of bounded ``[0, 1]`` action losses.
    propensity_required : bool
        Whether explicit logged propensities are required. Must be ``True``
        when ``feedback_mode == 'selected_action_bandit'`` and ``False`` when
        ``feedback_mode == 'full_information'``.
    context_free_reduction_rule : Identifier
        Explicit declaration of how the conditional model reduces to its
        unconditional baseline (e.g., ``'zero_context_or_infinite_l2_equals_unconditional_mean'``).

    Raises
    ------
    ValueError
        If ``scaling_mode == 'whole_sample_standardize'``, if action space has
        fewer than two unique actions, if feature references collide, or if
        ``propensity_required`` disagrees with ``feedback_mode``.
    """

    hypothesis: Reference
    lineage: DefinitionLineage
    statement: Identifier
    feature_specs: Annotated[tuple[ContextFeatureSpec, ...], Field(max_length=MAX_FEATURES)]
    scaling_mode: ScalingMode
    predictive_loss: PredictiveLoss
    feedback_mode: FeedbackMode
    parameter_sharing: ParameterSharing
    action_space: Annotated[tuple[Reference, ...], Field(min_length=2, max_length=MAX_ACTIONS)]
    outcome_semantics: UnitSemantics
    propensity_required: Annotated[bool, Field(strict=True)]
    context_free_reduction_rule: Identifier

    @model_validator(mode="after")
    def _validate_hypothesis(self) -> Self:
        """Enforce anti-leakage scaling, unique actions/features, and feedback assumptions."""
        if self.scaling_mode == "whole_sample_standardize":
            raise ValueError("Whole-sample scaling is rejected; use 'raw' or 'causal_online_standardize'")
        if self.feedback_mode == _MODE_BANDIT and not self.propensity_required:
            raise ValueError("Selected-action bandit mode requires propensity_required=True")
        if self.feedback_mode == _MODE_FULL and self.propensity_required:
            raise ValueError("Full-information mode must not declare propensity_required=True")
        spec_keys = [_ref_key(spec.feature) for spec in self.feature_specs]
        if len(spec_keys) != len(set(spec_keys)):
            raise ValueError("ContextHypothesis feature_specs must have unique versioned references")
        ordered_specs = tuple(sorted(self.feature_specs, key=lambda item: _ref_key(item.feature)))
        ordered_actions = ordered_references(self.action_space)
        object.__setattr__(self, "feature_specs", ordered_specs)
        object.__setattr__(self, "action_space", ordered_actions)
        return self


class ActionFeedbackEntry(CoreImmutable):
    """Typed feedback entry for one action in a decision step.

    Attributes
    ----------
    action : Reference
        Versioned action identifier.
    status : {'observed', 'unobserved', 'unavailable'}
        Explicit feedback availability state.
    loss : float or None, optional
        Bounded ``[0, 1]`` loss when ``status == 'observed'``; must be ``None``
        when ``status != 'observed'``.

    Raises
    ------
    ValueError
        If ``loss`` falls outside ``[0, 1]`` or disagrees with ``status``.
    """

    action: Reference
    status: FeedbackStatus
    loss: Binary64 | None = None

    @model_validator(mode="after")
    def _validate_loss(self) -> Self:
        """Enforce bounded ``[0, 1]`` observed losses and explicit missingness."""
        if self.status == _STATUS_OBSERVED:
            if self.loss is None or not 0.0 <= self.loss <= 1.0:
                raise ValueError("Observed action feedback requires a finite loss in [0, 1]")
        elif self.loss is not None:
            raise ValueError("Unobserved or unavailable action feedback must have loss=None")
        return self


class ContextDecisionStep(CoreContract):
    """One chronological decision step with pre-decision context and delayed feedback.

    Attributes
    ----------
    step_id : Reference
        Stable versioned identifier for idempotent step processing.
    decision_cutoff : Timestamp
        Instant at which the decision is made.
    feedback_available_at : Timestamp
        Instant at which feedback becomes eligible for model fitting; cannot
        precede ``decision_cutoff``.
    context : ContextSnapshot
        Point-in-time feature snapshot whose ``decision_cutoff`` must equal
        this step's ``decision_cutoff``.
    feedback_mode : {'full_information', 'selected_action_bandit'}
        Feedback regime of this step.
    executed_action : Reference or None, optional
        Executed action; required when ``feedback_mode == 'selected_action_bandit'``.
    logged_propensity : float or None, optional
        Strictly positive logging probability in ``(0, 1]`` when
        ``feedback_mode == 'selected_action_bandit'``; must be ``None`` when
        ``feedback_mode == 'full_information'``.
    feedback : tuple of ActionFeedbackEntry
        Unique per-action feedback entries canonicalized by action reference.

    Raises
    ------
    ValueError
        If feedback precedes decision cutoff, if snapshot cutoff mismatches, if
        a complete response panel is passed under ``selected_action_bandit``,
        or if propensity constraints are violated.
    """

    step_id: Reference
    decision_cutoff: Timestamp
    feedback_available_at: Timestamp
    context: ContextSnapshot
    feedback_mode: FeedbackMode
    executed_action: Reference | None = None
    logged_propensity: Binary64 | None = None
    feedback: Annotated[tuple[ActionFeedbackEntry, ...], Field(min_length=2, max_length=MAX_ACTIONS)]

    @model_validator(mode="after")
    def _validate_step(self) -> Self:
        """Validate chronology, unique actions, and strict partial-vs-full feedback support."""
        if self.feedback_available_at < self.decision_cutoff:
            raise ValueError("Feedback availability cannot precede decision cutoff")
        if self.context.decision_cutoff != self.decision_cutoff:
            raise ValueError("ContextSnapshot decision_cutoff must match ContextDecisionStep decision_cutoff")
        keys = [_ref_key(entry.action) for entry in self.feedback]
        if len(keys) != len(set(keys)):
            raise ValueError("ContextDecisionStep feedback must have unique action references")
        ordered = tuple(sorted(self.feedback, key=lambda entry: _ref_key(entry.action)))
        object.__setattr__(self, "feedback", ordered)
        if self.feedback_mode == _MODE_BANDIT:
            self._validate_bandit_feedback(ordered)
        elif self.logged_propensity is not None:
            raise ValueError("Full-information step must not carry a logged_propensity")
        return self

    def _validate_bandit_feedback(self, ordered: tuple[ActionFeedbackEntry, ...]) -> None:
        """Enforce genuine selected-action-only feedback with positive propensity."""
        if self.executed_action is None:
            raise ValueError("Selected-action bandit step requires executed_action")
        if self.logged_propensity is None or not 0.0 < self.logged_propensity <= 1.0:
            raise ValueError("Selected-action bandit step requires logged_propensity in (0, 1]")
        observed = [entry for entry in ordered if entry.status == _STATUS_OBSERVED]
        if len(observed) > 1:
            raise ValueError(
                "Selected-action bandit step cannot observe multiple actions; "
                "a complete response panel is not genuine logged bandit feedback"
            )
        if len(observed) == 1 and _ref_key(observed[0].action) != _ref_key(self.executed_action):
            raise ValueError("Observed bandit feedback must belong to executed_action")
        if all(_ref_key(entry.action) != _ref_key(self.executed_action) for entry in ordered):
            raise ValueError("executed_action must appear in feedback action space")


class ConditionalRidgeConfig(CoreContract):
    """Freeze hyperparameters and hypothesis for causal conditional ridge learning.

    Attributes
    ----------
    reference : Reference
        Stable versioned configuration identifier.
    hypothesis : ContextHypothesis
        Predeclared context hypothesis, feature specs, and feedback assumptions.
    regularization : float
        Strictly positive L2 penalty ``lambda > 0`` applied to context slopes
        (intercept is unpenalized so zero context reduces exactly to the
        unconditional mean).
    hedge_learning_rate : float
        Strictly positive learning rate ``eta > 0`` for mixture weights and the
        unconditional Hedge comparator.
    propensity_clip_min : float, optional
        Lower propensity clipping floor in ``(0, 1]`` for IPS-weighted bandit
        updates. Default is ``0.05``.
    forgetting_factor : float, optional
        Exponential forgetting factor ``gamma`` in ``(0, 1]`` applied to prior
        sufficient statistics before each update. Default is ``1.0`` (no
        forgetting).
    minimum_evidence_steps : int, optional
        Minimum evaluated steps required before declaring ``'context_improved'``.
        Default is ``10``.

    Raises
    ------
    ValueError
        If hyperparameters fall outside their valid mathematical domains.
    """

    reference: Reference
    hypothesis: ContextHypothesis
    regularization: Annotated[Binary64, Field(gt=0.0)]
    hedge_learning_rate: Annotated[Binary64, Field(gt=0.0)]
    propensity_clip_min: Annotated[Binary64, Field(gt=0.0, le=1.0)] = 0.05
    forgetting_factor: Annotated[Binary64, Field(gt=0.0, le=1.0)] = 1.0
    minimum_evidence_steps: Annotated[int, Field(strict=True, ge=1, le=MAX_STEPS)] = 10

    @model_validator(mode="after")
    def _validate_supported_assumptions(self) -> Self:
        """Reject predictive-loss or parameter-sharing modes unsupported by conditional ridge."""
        hyp = self.hypothesis
        if hyp.predictive_loss != _LOSS_SQUARED_01:
            raise ValueError(
                f"ConditionalRidgeConfig supports predictive_loss={_LOSS_SQUARED_01!r} only; "
                f"got {hyp.predictive_loss!r}"
            )
        if hyp.parameter_sharing == "shared_action_features":
            raise ValueError("ConditionalRidgeConfig does not support parameter_sharing='shared_action_features'")
        if hyp.parameter_sharing == "unconditional_intercept_only" and hyp.feature_specs:
            raise ValueError("parameter_sharing='unconditional_intercept_only' requires empty feature_specs")
        return self


class OnlineScalerState(CoreImmutable):
    """Causal Welford running mean and variance state for one feature.

    Attributes
    ----------
    feature : Reference
        Versioned feature identifier.
    count : int
        Number of past observed feature values incorporated.
    mean : float
        Running sample mean over past observed values.
    m2 : float
        Running sum of squared deviations from ``mean``.
    """

    feature: Reference
    count: Count
    mean: Binary64
    m2: Annotated[Binary64, Field(ge=0.0)]


class ActionLinearState(CoreImmutable):
    """Per-action sufficient statistics for regularized conditional ridge.

    Attributes
    ----------
    action : Reference
        Versioned action identifier.
    gram_matrix : tuple of tuple of float
        Weighted design Gram matrix ``sum_t w_t phi_t phi_t^T`` of shape
        ``(D, D)`` (without the diagonal L2 penalty, which is added at solve
        time so forgetting affects data statistics cleanly).
    rhs_vector : tuple of float
        Weighted target vector ``sum_t w_t y_t phi_t`` of length ``D``.
    weight_sum : float
        Total accumulated effective weight ``sum_t w_t >= 0``.
    observation_count : int
        Number of observed updates for this action.
    weighted_loss_sum : float
        Total accumulated ``sum_t w_t y_t`` for exact unconditional reduction.
    """

    action: Reference
    gram_matrix: tuple[tuple[Binary64, ...], ...]
    rhs_vector: tuple[Binary64, ...]
    weight_sum: Annotated[Binary64, Field(ge=0.0)]
    observation_count: Count
    weighted_loss_sum: Annotated[Binary64, Field(ge=0.0)]


class ContextLearnerStatePayload(CoreContract):
    """Complete serializable state payload for checkpointing and resumption.

    Attributes
    ----------
    config_fingerprint : Fingerprint
        Canonical fingerprint of the owning ``ConditionalRidgeConfig``.
    fit_cutoff : Timestamp or None
        Latest ``feedback_available_at`` incorporated into fitted parameters.
    processed_steps : tuple of tuple of (str, Fingerprint)
        Structured ``(canonical_step_key, step_fingerprint)`` pairs for
        unambiguous idempotent delivery across arbitrary step identifiers.
    pending_encodings : tuple of tuple of (str, Fingerprint, tuple of float)
        Decision-time encoded design vectors
        ``(canonical_step_key, snapshot_fingerprint, phi)`` retained for
        delayed feedback so later scaler updates never rewrite historical
        training coordinates and mismatched feedback snapshots are rejected.
    scaler_states : tuple of OnlineScalerState
        Per-feature causal online scaler statistics in canonical feature order.
    action_states : tuple of ActionLinearState
        Per-action ridge sufficient statistics in canonical action order.
    unconditional_hedge_losses : tuple of float
        Cumulative bounded losses for the unconditional Hedge comparator.
    model_ops_count : int
        Cumulative deterministic arithmetic operations performed by the learner.
    """

    config_fingerprint: Fingerprint
    fit_cutoff: Timestamp | None
    processed_steps: tuple[tuple[str, Fingerprint], ...]
    pending_encodings: tuple[tuple[str, Fingerprint, tuple[Binary64, ...]], ...] = ()
    scaler_states: tuple[OnlineScalerState, ...]
    action_states: tuple[ActionLinearState, ...]
    unconditional_hedge_losses: tuple[Binary64, ...]
    model_ops_count: OpCount


class ActionScore(CoreImmutable):
    """Predicted bounded loss for one action, distinct from mixture weights.

    Attributes
    ----------
    action : Reference
        Versioned action identifier.
    value : float
        Predicted bounded loss in ``[0, 1]``.
    """

    action: Reference
    value: Annotated[Binary64, Field(ge=0.0, le=1.0)]


class ContextDecision(CoreContract):
    """One causal decision emitted at ``decision_cutoff`` with full provenance.

    Attributes
    ----------
    step_id : Reference
        Versioned step identifier.
    decision_cutoff : Timestamp
        Cutoff instant for this decision.
    fit_cutoff : Timestamp or None
        Latest feedback instant incorporated in the model at decision time;
        always ``None`` or ``<= decision_cutoff``.
    feedback_mode : {'full_information', 'selected_action_bandit'}
        Declared feedback regime of the owning hypothesis.
    predicted_losses : tuple of ActionScore
        Per-action predicted bounded losses in ``[0, 1]`` (not probabilities).
    mixture_weights : tuple of Weight
        Simplex mixture weights derived from predicted losses (not calibrated
        probabilities).
    selected_action : Reference
        Deterministic action minimizing predicted loss.
    unconditional_selected_action : Reference
        Context-free unconditional mean baseline selection at the same cutoff.
    used_feature_ids : tuple of str
        Canonical keys of observed features active in this prediction.
    missing_feature_ids : tuple of str
        Canonical keys of non-observed features at this decision.
    reduced_to_context_free : bool
        True when all context and missingness-indicator slope coordinates in
        the design vector are identically zero (for example, no features
        declared, causal-scaling warmup before variance is established, or
        observed raw features equal to zero). Missing features with explicit
        missingness indicators set this flag to False.
    operational_cost_flops : int
        Measured deterministic arithmetic operation count for this prediction.
    """

    step_id: Reference
    decision_cutoff: Timestamp
    fit_cutoff: Timestamp | None
    feedback_mode: FeedbackMode
    predicted_losses: tuple[ActionScore, ...]
    mixture_weights: tuple[Weight, ...]
    selected_action: Reference
    unconditional_selected_action: Reference
    used_feature_ids: tuple[str, ...]
    missing_feature_ids: tuple[str, ...]
    reduced_to_context_free: Annotated[bool, Field(strict=True)]
    operational_cost_flops: OpCount

    @model_validator(mode="after")
    def _validate_fit_cutoff(self) -> Self:
        """Guarantee that fitted parameters never exceed the decision cutoff."""
        if self.fit_cutoff is not None and self.fit_cutoff > self.decision_cutoff:
            raise ValueError("Decision fit_cutoff cannot exceed decision_cutoff")
        return self


class AblationArmSummary(CoreContract):
    """Prequential summary for one arm in a chronological context comparison.

    Attributes
    ----------
    arm_id : Identifier
        Arm identifier (e.g., ``'context_conditioned'``,
        ``'context_free_unconditional'``, ``'context_free_hedge'``, or
        ``'ablated_drop_<feature_id>_v<version>'``).
    evaluated_steps : int
        Number of chronological steps evaluated for this arm.
    observed_outcome_steps : int
        Number of steps with an observed selection outcome (never conflated
        with unavailable outcomes).
    mean_selected_loss : float or None
        Mean realized bounded loss (full-information) or clipped IPS loss
        estimate (selected-action bandit) over observed outcome steps, or
        ``None`` when no outcomes were observed.
    mean_predictive_mse : float or None
        Mean squared prediction error across observed action feedback entries,
        or ``None`` when no feedback entries were observed.
    cumulative_operational_cost_flops : int
        Total measured arithmetic operations for fitting and predicting.
    effective_context_used_steps : int
        Steps where at least one non-zero context coordinate entered prediction.
    context_free_fallback_steps : int
        Steps where prediction reduced to the context-free intercept.
    """

    arm_id: Identifier
    evaluated_steps: Count
    observed_outcome_steps: Count
    mean_selected_loss: Annotated[Binary64, Field(ge=0.0)] | None
    mean_predictive_mse: Annotated[Binary64, Field(ge=0.0)] | None
    cumulative_operational_cost_flops: OpCount
    effective_context_used_steps: Count
    context_free_fallback_steps: Count


class ContextEvaluationReport(CoreContract):
    """Reproducible chronological comparison of context-conditioned vs baseline arms.

    Attributes
    ----------
    hypothesis_fingerprint : Fingerprint
        Canonical fingerprint of the evaluated ``ContextHypothesis``.
    config_fingerprint : Fingerprint
        Canonical fingerprint of the evaluated ``ConditionalRidgeConfig``.
    feedback_mode : {'full_information', 'selected_action_bandit'}
        Feedback regime under which the evaluation ran.
    evaluated_steps : int
        Total number of evaluated chronological decision steps.
    comparable_outcome_steps : int
        Number of steps where both ``context_conditioned`` and
        ``context_free_unconditional`` had observed selection outcomes.
    max_fit_cutoff : Timestamp or None
        Maximum ``fit_cutoff`` observed across all decisions.
    arms : tuple of AblationArmSummary
        Ordered summaries for the context-conditioned arm, context-free
        baselines, and prospective leave-one-feature-out ablations.
    delta_vs_unconditional_loss : float or None
        Paired mean difference on ``comparable_outcome_steps``
        (``context_conditioned - context_free_unconditional``), or ``None``
        when ``comparable_outcome_steps == 0``. Negative values indicate lower
        loss with context; zero or positive values retain no-skill or degraded
        outcomes honestly.
    evidence_disposition : {'context_improved', 'no_skill_or_degraded', 'insufficient_evidence'}
        Conservative disposition based on ``comparable_outcome_steps`` and
        ``delta_vs_unconditional_loss``.
    fit_cutoff_audit_passed : bool
        True if every single step satisfied ``fit_cutoff <= decision_cutoff``.
    """

    hypothesis_fingerprint: Fingerprint
    config_fingerprint: Fingerprint
    feedback_mode: FeedbackMode
    evaluated_steps: Count
    comparable_outcome_steps: Count
    max_fit_cutoff: Timestamp | None
    arms: tuple[AblationArmSummary, ...]
    delta_vs_unconditional_loss: Binary64 | None
    evidence_disposition: EvidenceDisposition
    fit_cutoff_audit_passed: Annotated[bool, Field(strict=True)]
