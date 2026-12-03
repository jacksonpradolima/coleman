"""Causal context-conditioned learning with chronological feature contracts (#375).

Implements regularized conditional ridge regression against exact unconditional
baselines (unconditional running mean and unconditional Hedge) under strict
chronological feature availability and delayed-feedback cutoffs:

- ``full_information``: updates all observed actions without invoking native
  LinUCB equations or UCB exploration bonuses.
- ``selected_action_bandit``: updates only the executed action using clipped
  inverse-propensity weighting (IPS), never accessing counterfactual losses.
- Exact context-free reduction: the intercept is unpenalized while context
  slopes carry ``lambda > 0`` L2 regularization, so when context and
  missingness-indicator coordinates are identically zero across observations
  (or as ``lambda -> infinity``), predictions reduce identically to the
  weighted unconditional mean.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

from coleman.core.actions import Weight
from coleman.core.identity import Reference
from coleman.core.primitives import canonical_json, fingerprint
from coleman.core.temporal import Timestamp
from coleman.learning._context_eval import (
    audit_future_perturbation_invariance,
    evaluate_context_prequential,
)
from coleman.learning.context_contracts import (
    ActionLinearState,
    ActionScore,
    ConditionalRidgeConfig,
    ContextDecision,
    ContextDecisionStep,
    ContextFeatureSpec,
    ContextFeatureValue,
    ContextLearnerStatePayload,
    ContextSnapshot,
    OnlineScalerState,
    ScalingMode,
)
from coleman.objectives.bindings import DefinitionBinding
from coleman.state.contracts import AlgorithmState, StateBinding

__all__ = [
    "CONTEXT_LEARNER_CODEC",
    "CONTEXT_LEARNER_IMPLEMENTATION",
    "ContextConditionedLearner",
    "audit_future_perturbation_invariance",
    "evaluate_context_prequential",
]

CONTEXT_LEARNER_CODEC = Reference(id="context-conditioned-ridge-state", version="1")
_STATUS_OBSERVED = "observed"
_MODE_FULL = "full_information"
CONTEXT_LEARNER_IMPLEMENTATION = DefinitionBinding(
    reference=Reference(id="context-conditioned-ridge", version="1"),
    definition_fingerprint=fingerprint(
        {
            "family": "causal-conditional-ridge-vs-unconditional",
            "full_information": "weighted_l2_ridge_unpenalized_intercept_no_linucb",
            "selected_action_bandit": "clipped_ips_weighted_ridge_executed_action_only",
            "scaling": "causal_online_welford_no_whole_sample_peeking",
            "context_free_reduction": "zero_context_equals_exact_unconditional_mean",
        }
    ),
)


def _ref_key(ref: Reference) -> str:
    """Return unambiguous collision-free canonical key for a versioned Reference."""
    return canonical_json([ref.id, ref.version])


def _clip01(value: float) -> float:
    """Clip a finite scalar to the bounded ``[0, 1]`` loss interval."""
    if value <= 0.0:
        return 0.0
    if value >= 1.0:
        return 1.0
    return value


def _solve_spd(matrix: list[list[float]], rhs: list[float]) -> list[float]:
    """Solve a symmetric positive-definite linear system via Cholesky factorization."""
    dim = len(rhs)
    lower = [[0.0] * dim for _ in range(dim)]
    for i in range(dim):
        for j in range(i + 1):
            total = math.fsum(lower[i][k] * lower[j][k] for k in range(j))
            if i == j:
                diag = matrix[i][i] - total
                if not math.isfinite(diag) or diag <= 1e-15:
                    raise ValueError("Conditional ridge Gram matrix is not strictly positive definite")
                lower[i][j] = math.sqrt(diag)
            else:
                lower[i][j] = (matrix[i][j] - total) / lower[j][j]
    forward = [0.0] * dim
    for i in range(dim):
        forward[i] = (rhs[i] - math.fsum(lower[i][k] * forward[k] for k in range(i))) / lower[i][i]
    solution = [0.0] * dim
    for i in range(dim - 1, -1, -1):
        solution[i] = (forward[i] - math.fsum(lower[k][i] * solution[k] for k in range(i + 1, dim))) / lower[i][i]
    return solution


def _softmax_mixture(
    actions: tuple[Reference, ...],
    losses: Sequence[float],
    learning_rate: float,
) -> tuple[Weight, ...]:
    """Convert per-action losses into simplex mixture weights via log-sum-exp."""
    logits = [-learning_rate * loss for loss in losses]
    peak = max(logits)
    raw = [math.exp(val - peak) for val in logits]
    total = math.fsum(raw)
    if not math.isfinite(total) or total <= 0.0:
        raise ValueError("Mixture weight normalization underflowed or became nonfinite")
    return tuple(Weight(member=action, value=val / total) for action, val in zip(actions, raw, strict=True))


def _update_welford(state: OnlineScalerState, value: float) -> OnlineScalerState:
    """Advance causal Welford online mean and M2 by one observed feature value."""
    new_count = state.count + 1
    delta = value - state.mean
    new_mean = state.mean + delta / new_count
    delta2 = value - new_mean
    new_m2 = max(0.0, state.m2 + delta * delta2)
    return OnlineScalerState(feature=state.feature, count=new_count, mean=new_mean, m2=new_m2)


def _encode_single_feature(
    spec: ContextFeatureSpec,
    item: ContextFeatureValue | None,
    scaler: OnlineScalerState,
    scaling_mode: ScalingMode,
) -> tuple[float, float, bool]:
    """Encode one declared feature into ``(scaled_value, missing_indicator, is_observed)``."""
    if item is None or item.status != _STATUS_OBSERVED:
        if spec.missingness_policy == "reject_missing":
            raise ValueError(f"Feature {spec.feature.id!r} is missing under policy 'reject_missing'")
        return 0.0, 1.0, False
    if item.unit_semantics != spec.unit_semantics:
        raise ValueError(
            f"Feature {spec.feature.id!r} unit mismatch: expected {spec.unit_semantics}, got {item.unit_semantics}"
        )
    assert item.value is not None
    raw_val = float(item.value)
    if not spec.allow_negative and raw_val < 0.0:
        raise ValueError(f"Feature {spec.feature.id!r} received negative value {raw_val} with allow_negative=False")
    if scaling_mode == "raw":
        return raw_val, 0.0, True
    if scaler.count < 2:
        return 0.0, 0.0, True
    variance = scaler.m2 / (scaler.count - 1)
    std = math.sqrt(variance) if variance > 0.0 else 0.0
    if std <= 1e-12:
        return 0.0, 0.0, True
    return (raw_val - scaler.mean) / std, 0.0, True


def _index_snapshot_features(
    specs: tuple[ContextFeatureSpec, ...],
    snapshot: ContextSnapshot,
) -> dict[str, ContextFeatureValue]:
    """Index snapshot features by canonical key and reject undeclared features."""
    spec_keys = {_ref_key(spec.feature) for spec in specs}
    by_key: dict[str, ContextFeatureValue] = {}
    for feat in snapshot.features:
        key = _ref_key(feat.feature)
        if key not in spec_keys:
            raise ValueError(f"Snapshot contains undeclared feature {feat.feature.id!r}")
        by_key[key] = feat
    return by_key


def _encode_snapshot(
    specs: tuple[ContextFeatureSpec, ...],
    scaling_mode: ScalingMode,
    scalers: tuple[OnlineScalerState, ...],
    snapshot: ContextSnapshot,
) -> tuple[tuple[float, ...], tuple[str, ...], tuple[str, ...], bool, int]:
    """Encode a validated ``ContextSnapshot`` into a causal design vector ``phi``."""
    by_key = _index_snapshot_features(specs, snapshot)
    phi: list[float] = [1.0]
    used: list[str] = []
    missing: list[str] = []
    flops = 0
    for spec, scaler in zip(specs, scalers, strict=True):
        key = _ref_key(spec.feature)
        val, miss, observed = _encode_single_feature(spec, by_key.get(key), scaler, scaling_mode)
        phi.extend((val, miss))
        flops += 4 if observed else 1
        (used if observed else missing).append(key)
    return tuple(phi), tuple(used), tuple(missing), all(math.isclose(c, 0.0, abs_tol=0.0) for c in phi[1:]), flops


def _empty_action_state(action: Reference, dim: int) -> ActionLinearState:
    """Construct zeroed sufficient statistics for one action."""
    zeros_row = tuple(0.0 for _ in range(dim))
    return ActionLinearState(
        action=action,
        gram_matrix=tuple(zeros_row for _ in range(dim)),
        rhs_vector=zeros_row,
        weight_sum=0.0,
        observation_count=0,
        weighted_loss_sum=0.0,
    )


def _predict_action_loss(
    state: ActionLinearState,
    phi: tuple[float, ...],
    regularization: float,
) -> tuple[float, int]:
    """Predict bounded ``[0, 1]`` loss for one action and return ``(loss, flops)``."""
    dim = len(phi)
    if state.weight_sum <= 0.0:
        return 0.5, 1
    matrix = [list(row) for row in state.gram_matrix]
    for idx in range(1, dim):
        matrix[idx][idx] = math.fsum((matrix[idx][idx], regularization))
    theta = _solve_spd(matrix, list(state.rhs_vector))
    raw_pred = math.fsum(t * x for t, x in zip(theta, phi, strict=True))
    # Approximate Cholesky + dot-product operation count: D^3/3 + 2*D^2 + 2*D
    flops = max(1, (dim * dim * dim) // 3 + 2 * dim * dim + 2 * dim)
    return _clip01(raw_pred), flops


def _update_action_state(
    state: ActionLinearState,
    phi: tuple[float, ...],
    loss: float,
    weight: float,
    forgetting_factor: float,
) -> tuple[ActionLinearState, int]:
    """Update per-action ridge sufficient statistics with one weighted observation."""
    dim = len(phi)
    gamma = forgetting_factor
    new_gram = tuple(
        tuple(math.fsum((gamma * state.gram_matrix[i][j], weight * phi[i] * phi[j])) for j in range(dim))
        for i in range(dim)
    )
    new_rhs = tuple(math.fsum((gamma * state.rhs_vector[i], weight * loss * phi[i])) for i in range(dim))
    new_weight_sum = math.fsum((gamma * state.weight_sum, weight))
    new_loss_sum = math.fsum((gamma * state.weighted_loss_sum, weight * loss))
    updated = ActionLinearState(
        action=state.action,
        gram_matrix=new_gram,
        rhs_vector=new_rhs,
        weight_sum=new_weight_sum,
        observation_count=state.observation_count + 1,
        weighted_loss_sum=new_loss_sum,
    )
    flops = 3 * dim * dim + 3 * dim
    return updated, flops


@dataclass
class _StepTracker:
    """Internal idempotency index and snapshot-bound decision-time encoding cache."""

    processed: dict[str, str] = field(default_factory=dict)
    pending_encodings: dict[str, tuple[str, tuple[float, ...]]] = field(default_factory=dict)


class ContextConditionedLearner:
    """Causal regularized conditional ridge learner with checkpoint recovery.

    Parameters
    ----------
    config : ConditionalRidgeConfig
        Frozen hypothesis, feature specifications, and regularization config.

    Notes
    -----
    The intercept is unpenalized while all context and missingness-indicator
    slopes carry L2 regularization ``config.regularization > 0``. When context
    and missingness-indicator coordinates are identically zero across
    observations (or as ``regularization -> infinity``), predictions equal the
    exact weighted unconditional mean for every action.
    """

    def __init__(self, config: ConditionalRidgeConfig) -> None:
        """Initialize an empty causal learner from a frozen configuration."""
        self.config = ConditionalRidgeConfig.model_validate(config)
        dim = 1 + 2 * len(self.config.hypothesis.feature_specs)
        self._fit_cutoff: Timestamp | None = None
        self._tracker = _StepTracker()
        self._scalers: list[OnlineScalerState] = [
            OnlineScalerState(feature=spec.feature, count=0, mean=0.0, m2=0.0)
            for spec in self.config.hypothesis.feature_specs
        ]
        self._action_states: list[ActionLinearState] = [
            _empty_action_state(action, dim) for action in self.config.hypothesis.action_space
        ]
        self._unconditional_hedge_losses: list[float] = [0.0 for _ in self.config.hypothesis.action_space]
        self._model_ops_count: int = 0

    @property
    def fit_cutoff(self) -> Timestamp | None:
        """Return latest feedback availability timestamp incorporated in state.

        Returns
        -------
        Timestamp or None
            Latest fitted feedback timestamp, or ``None`` before any update.
        """
        return self._fit_cutoff

    @property
    def model_ops_count(self) -> int:
        """Return cumulative deterministic arithmetic operation count.

        Returns
        -------
        int
            Total arithmetic operations accumulated across predictions and fits.
        """
        return self._model_ops_count

    def unconditional_mean_losses(self) -> tuple[float, ...]:
        """Return exact per-action weighted unconditional mean losses.

        Returns
        -------
        tuple of float
            Per-action unconditional mean losses in ``[0, 1]`` (``0.5`` when
            an action has zero accumulated weight).
        """
        return tuple(
            _clip01(state.weighted_loss_sum / state.weight_sum) if state.weight_sum > 0.0 else 0.5
            for state in self._action_states
        )

    def unconditional_hedge_weights(self) -> tuple[Weight, ...]:
        """Return context-free unconditional Hedge simplex mixture weights.

        Returns
        -------
        tuple of Weight
            Simplex mixture weights over ``config.hypothesis.action_space``.
        """
        return _softmax_mixture(
            self.config.hypothesis.action_space,
            self._unconditional_hedge_losses,
            self.config.hedge_learning_rate,
        )

    def predict(self, snapshot: ContextSnapshot, step_id: Reference) -> ContextDecision:
        """Emit a causal decision at ``snapshot.decision_cutoff``.

        Parameters
        ----------
        snapshot : ContextSnapshot
            Point-in-time feature snapshot whose cutoff must be ``>= fit_cutoff``.
        step_id : Reference
            Versioned identifier for the decision step.

        Returns
        -------
        ContextDecision
            Predicted bounded losses, simplex mixture weights, selected action,
            unconditional baseline action, and measured operation cost.

        Raises
        ------
        ValueError
            If ``fit_cutoff > snapshot.decision_cutoff``, or if feature units,
            declarations, or missingness policies are violated.
        """
        snapshot = ContextSnapshot.model_validate(snapshot)
        if self._fit_cutoff is not None and self._fit_cutoff > snapshot.decision_cutoff:
            raise ValueError(
                f"Retroactive prediction rejected: fit_cutoff ({self._fit_cutoff.isoformat()}) "
                f"exceeds decision_cutoff ({snapshot.decision_cutoff.isoformat()})"
            )
        phi, used, missing, _, enc_flops = _encode_snapshot(
            self.config.hypothesis.feature_specs,
            self.config.hypothesis.scaling_mode,
            tuple(self._scalers),
            snapshot,
        )
        phi = self._cache_pending_encoding(step_id, snapshot, phi)
        pred_losses, solve_flops = self._predict_all_actions(phi)
        total_flops = enc_flops + solve_flops
        actions = self.config.hypothesis.action_space
        uncond_losses = self.unconditional_mean_losses()
        query_zero = all(math.isclose(c, 0.0, abs_tol=0.0) for c in phi[1:])
        reduced = query_zero and all(
            math.isclose(p, u, rel_tol=0.0, abs_tol=1e-12) for p, u in zip(pred_losses, uncond_losses, strict=True)
        )
        self._model_ops_count += total_flops
        return ContextDecision(
            schema_version=1,
            step_id=step_id,
            decision_cutoff=snapshot.decision_cutoff,
            fit_cutoff=self._fit_cutoff,
            feedback_mode=self.config.hypothesis.feedback_mode,
            predicted_losses=tuple(ActionScore(action=a, value=v) for a, v in zip(actions, pred_losses, strict=True)),
            mixture_weights=_softmax_mixture(actions, pred_losses, self.config.hedge_learning_rate),
            selected_action=actions[min(range(len(actions)), key=lambda i: pred_losses[i])],
            unconditional_selected_action=actions[min(range(len(actions)), key=lambda i: uncond_losses[i])],
            used_feature_ids=used,
            missing_feature_ids=missing,
            reduced_to_context_free=reduced,
            operational_cost_flops=total_flops,
        )

    def _cache_pending_encoding(
        self,
        step_id: Reference,
        snapshot: ContextSnapshot,
        phi: tuple[float, ...],
    ) -> tuple[float, ...]:
        """Bind a pending step's decision-time encoding to its snapshot fingerprint."""
        step_key = _ref_key(step_id)
        if step_key in self._tracker.processed:
            return phi
        snap_fp = snapshot.fingerprint
        existing = self._tracker.pending_encodings.get(step_key)
        if existing is not None:
            if existing[0] != snap_fp:
                raise ValueError(f"Conflicting ContextSnapshot for pending step_id {step_id.id!r}")
            return existing[1]
        self._tracker.pending_encodings[step_key] = (snap_fp, phi)
        return phi

    def _predict_all_actions(self, phi: tuple[float, ...]) -> tuple[list[float], int]:
        """Compute predicted bounded losses and total FLOPs for all declared actions."""
        pred_losses: list[float] = []
        solve_flops = 0
        for state in self._action_states:
            loss_hat, flops = _predict_action_loss(state, phi, self.config.regularization)
            pred_losses.append(loss_hat)
            solve_flops += flops
        return pred_losses, solve_flops

    def observe(self, step: ContextDecisionStep) -> bool:
        """Idempotently incorporate one chronological step's feedback.

        Parameters
        ----------
        step : ContextDecisionStep
            Validated decision step with pre-decision context and feedback.

        Returns
        -------
        bool
            ``True`` if the step was newly incorporated; ``False`` if an
            identical duplicate ``step_id`` was already processed.

        Raises
        ------
        ValueError
            If a duplicate ``step_id`` carries conflicting content, if
            ``feedback_mode`` or action space mismatches the hypothesis, or if
            feature contracts are violated.
        """
        step = ContextDecisionStep.model_validate(step)
        step_key = _ref_key(step.step_id)
        step_fp = step.fingerprint
        existing = self._tracker.processed.get(step_key)
        if existing is not None:
            if existing != step_fp:
                raise ValueError(f"Conflicting duplicate step_id {step.step_id.id!r}")
            return False

        self._validate_step_alignment(step)
        current_phi, _, _, _, enc_flops = _encode_snapshot(
            self.config.hypothesis.feature_specs,
            self.config.hypothesis.scaling_mode,
            tuple(self._scalers),
            step.context,
        )
        cached = self._tracker.pending_encodings.get(step_key)
        if cached is not None:
            if cached[0] != step.context.fingerprint:
                raise ValueError(
                    f"Observed context snapshot for step_id {step.step_id.id!r} "
                    "does not match predicted decision snapshot"
                )
            phi = cached[1]
        else:
            phi = current_phi
        new_actions, new_hedge, fb_flops = self._stage_feedback_updates(step, phi)
        new_scalers = self._stage_scalers(step.context)
        # Commit all staged mutations atomically only after every validation succeeds
        self._action_states = new_actions
        self._unconditional_hedge_losses = new_hedge
        self._scalers = new_scalers
        self._tracker.pending_encodings.pop(step_key, None)
        self._fit_cutoff = (
            step.feedback_available_at
            if self._fit_cutoff is None
            else max(self._fit_cutoff, step.feedback_available_at)
        )
        self._tracker.processed[step_key] = step_fp
        self._model_ops_count += enc_flops + fb_flops
        return True

    def _validate_step_alignment(self, step: ContextDecisionStep) -> None:
        """Verify step feedback mode and action space match the frozen hypothesis."""
        hyp = self.config.hypothesis
        if step.feedback_mode != hyp.feedback_mode:
            raise ValueError(
                f"Step feedback_mode {step.feedback_mode!r} does not match hypothesis {hyp.feedback_mode!r}"
            )
        expected_actions = tuple(_ref_key(a) for a in hyp.action_space)
        step_actions = tuple(_ref_key(entry.action) for entry in step.feedback)
        if step_actions != expected_actions:
            raise ValueError("Step feedback actions must match hypothesis action_space exactly")

    def _stage_feedback_updates(
        self,
        step: ContextDecisionStep,
        phi: tuple[float, ...],
    ) -> tuple[list[ActionLinearState], list[float], int]:
        """Stage action and Hedge updates without mutating learner state."""
        staged_actions = list(self._action_states)
        staged_hedge = list(self._unconditional_hedge_losses)
        total_flops = 0
        gamma = self.config.forgetting_factor
        if step.feedback_mode == _MODE_FULL:
            for idx, entry in enumerate(step.feedback):
                if entry.status == _STATUS_OBSERVED and entry.loss is not None:
                    updated, flops = _update_action_state(staged_actions[idx], phi, float(entry.loss), 1.0, gamma)
                    staged_actions[idx] = updated
                    staged_hedge[idx] = math.fsum((staged_hedge[idx], float(entry.loss)))
                    total_flops += flops
            return staged_actions, staged_hedge, total_flops

        assert step.executed_action is not None and step.logged_propensity is not None
        exec_key = _ref_key(step.executed_action)
        eff_propensity = max(float(step.logged_propensity), float(self.config.propensity_clip_min))
        ips_weight = 1.0 / eff_propensity
        for idx, entry in enumerate(step.feedback):
            if _ref_key(entry.action) == exec_key and entry.status == _STATUS_OBSERVED and entry.loss is not None:
                updated, flops = _update_action_state(staged_actions[idx], phi, float(entry.loss), ips_weight, gamma)
                staged_actions[idx] = updated
                staged_hedge[idx] = math.fsum((staged_hedge[idx], ips_weight * float(entry.loss)))
                total_flops += flops
                break
        return staged_actions, staged_hedge, total_flops

    def _stage_scalers(self, snapshot: ContextSnapshot) -> list[OnlineScalerState]:
        """Stage causal Welford scaler updates without mutating learner state."""
        staged = list(self._scalers)
        by_key = {_ref_key(item.feature): item for item in snapshot.features}
        for idx, spec in enumerate(self.config.hypothesis.feature_specs):
            item = by_key.get(_ref_key(spec.feature))
            if item is not None and item.status == _STATUS_OBSERVED and item.value is not None:
                staged[idx] = _update_welford(staged[idx], float(item.value))
        return staged

    def to_payload(self) -> ContextLearnerStatePayload:
        """Export complete deterministic learner state payload.

        Returns
        -------
        ContextLearnerStatePayload
            Versioned immutable snapshot of all owned sufficient statistics.
        """
        encoded_steps = tuple(
            (step_key, self._tracker.processed[step_key]) for step_key in sorted(self._tracker.processed)
        )
        pending_items = tuple(
            (step_key, self._tracker.pending_encodings[step_key][0], self._tracker.pending_encodings[step_key][1])
            for step_key in sorted(self._tracker.pending_encodings)
        )
        return ContextLearnerStatePayload(
            schema_version=1,
            config_fingerprint=self.config.fingerprint,
            fit_cutoff=self._fit_cutoff,
            processed_steps=encoded_steps,
            pending_encodings=pending_items,
            scaler_states=tuple(self._scalers),
            action_states=tuple(self._action_states),
            unconditional_hedge_losses=tuple(self._unconditional_hedge_losses),
            model_ops_count=self._model_ops_count,
        )

    def to_algorithm_state(self, owner: Reference) -> AlgorithmState[ContextLearnerStatePayload]:
        """Serialize learner state into a versioned ``AlgorithmState`` envelope.

        Parameters
        ----------
        owner : Reference
            Versioned logical owner identifier for the persisted state record.

        Returns
        -------
        AlgorithmState
            Canonical checkpoint envelope bound to owner, configuration, and codec.
        """
        payload = self.to_payload()
        binding = StateBinding(
            owner=Reference.model_validate(owner),
            implementation=CONTEXT_LEARNER_IMPLEMENTATION,
            state_codec=CONTEXT_LEARNER_CODEC,
            configuration_fingerprint=self.config.fingerprint,
        )
        return AlgorithmState[ContextLearnerStatePayload](
            schema_version=1,
            binding=binding,
            payload=payload,
        )

    @classmethod
    def from_algorithm_state(
        cls,
        config: ConditionalRidgeConfig,
        state: AlgorithmState[ContextLearnerStatePayload],
    ) -> ContextConditionedLearner:
        """Restore a learner from a verified ``AlgorithmState`` checkpoint.

        Parameters
        ----------
        config : ConditionalRidgeConfig
            Owning configuration whose fingerprint must match the checkpoint.
        state : AlgorithmState
            Persisted state envelope to verify and restore.

        Returns
        -------
        ContextConditionedLearner
            Restored learner ready for exact continuation.

        Raises
        ------
        ValueError
            If codec, implementation, configuration fingerprint, or payload
            dimensions mismatch.
        """
        validated = AlgorithmState[ContextLearnerStatePayload].model_validate(state)
        config = ConditionalRidgeConfig.model_validate(config)
        if validated.binding.state_codec != CONTEXT_LEARNER_CODEC:
            raise ValueError(f"Unsupported context learner codec {validated.binding.state_codec}")
        if validated.binding.implementation != CONTEXT_LEARNER_IMPLEMENTATION:
            raise ValueError("Context learner implementation binding mismatch")
        if validated.binding.configuration_fingerprint != config.fingerprint:
            raise ValueError("Checkpoint configuration fingerprint does not match config")

        payload = ContextLearnerStatePayload.model_validate(validated.payload)
        _validate_payload_alignment(config, payload)

        learner = cls(config)
        learner._fit_cutoff = payload.fit_cutoff
        learner._tracker = _StepTracker(
            processed=dict(payload.processed_steps),
            pending_encodings={key: (snap_fp, vec) for key, snap_fp, vec in payload.pending_encodings},
        )
        learner._scalers = list(payload.scaler_states)
        learner._action_states = list(payload.action_states)
        learner._unconditional_hedge_losses = list(payload.unconditional_hedge_losses)
        learner._model_ops_count = payload.model_ops_count
        return learner


def _validate_payload_alignment(
    config: ConditionalRidgeConfig,
    payload: ContextLearnerStatePayload,
) -> None:
    """Validate complete checkpoint payload dimensions, references, and step keys."""
    if payload.config_fingerprint != config.fingerprint:
        raise ValueError("Payload configuration fingerprint does not match config")
    expected_features = [spec.feature for spec in config.hypothesis.feature_specs]
    if [s.feature for s in payload.scaler_states] != expected_features:
        raise ValueError("Checkpoint scaler features mismatch declared feature_specs")
    expected_actions = list(config.hypothesis.action_space)
    if [a.action for a in payload.action_states] != expected_actions:
        raise ValueError("Checkpoint action states mismatch declared action_space")
    if len(payload.unconditional_hedge_losses) != len(expected_actions):
        raise ValueError("Checkpoint unconditional_hedge_losses length mismatches action_space")
    dim = 1 + 2 * len(expected_features)
    for action_state in payload.action_states:
        if (
            len(action_state.gram_matrix) != dim
            or any(len(row) != dim for row in action_state.gram_matrix)
            or len(action_state.rhs_vector) != dim
        ):
            raise ValueError("Checkpoint action Gram/RHS dimensions mismatch feature dimension")
    if any(len(vec) != dim for _, _, vec in payload.pending_encodings):
        raise ValueError("Checkpoint pending_encodings dimensions mismatch feature dimension")
