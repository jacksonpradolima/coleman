"""Causal context-conditioned learning with chronological feature contracts (#375).

Implements regularized conditional ridge regression against exact unconditional
baselines (unconditional running mean and unconditional Hedge) under strict
chronological feature availability and delayed-feedback cutoffs:

- ``full_information``: updates all observed actions without invoking native
  LinUCB equations or UCB exploration bonuses.
- ``selected_action_bandit``: updates only the executed action using clipped
  inverse-propensity weighting (IPS), never accessing counterfactual losses.
- Exact context-free reduction: the intercept is unpenalized while context
  slopes carry ``lambda > 0`` L2 regularization, so zero context coordinates
  reduce identically to the weighted unconditional mean.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from coleman.core.actions import Weight
from coleman.core.identity import Reference
from coleman.core.primitives import canonical_json, fingerprint
from coleman.core.temporal import Timestamp
from coleman.learning.context_contracts import (
    AblationArmSummary,
    ActionLinearState,
    ActionScore,
    ConditionalRidgeConfig,
    ContextDecision,
    ContextDecisionStep,
    ContextEvaluationReport,
    ContextFeatureSpec,
    ContextFeatureValue,
    ContextHypothesis,
    ContextLearnerStatePayload,
    ContextSnapshot,
    EvidenceDisposition,
    OnlineScalerState,
    ScalingMode,
)
from coleman.objectives.bindings import DefinitionBinding
from coleman.state.contracts import AlgorithmState, StateBinding

CONTEXT_LEARNER_CODEC = Reference(id="context-conditioned-ridge-state", version="1")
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
    if item is None or item.status != "observed":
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
    return tuple(phi), tuple(used), tuple(missing), all(c == 0.0 for c in phi[1:]), flops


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


class ContextConditionedLearner:
    """Causal regularized conditional ridge learner with checkpoint recovery.

    Parameters
    ----------
    config : ConditionalRidgeConfig
        Frozen hypothesis, feature specifications, and regularization config.

    Notes
    -----
    The intercept is unpenalized while all context and missingness-indicator
    slopes carry L2 regularization ``config.regularization > 0``. When all
    context coordinates are zero, predictions equal the exact weighted
    unconditional mean for every action.
    """

    def __init__(self, config: ConditionalRidgeConfig) -> None:
        """Initialize an empty causal learner from a frozen configuration."""
        self.config = ConditionalRidgeConfig.model_validate(config)
        dim = 1 + 2 * len(self.config.hypothesis.feature_specs)
        self._fit_cutoff: Timestamp | None = None
        self._processed_steps: dict[str, str] = {}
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
        phi, used, missing, reduced, enc_flops = _encode_snapshot(
            self.config.hypothesis.feature_specs,
            self.config.hypothesis.scaling_mode,
            tuple(self._scalers),
            snapshot,
        )
        pred_losses, solve_flops = self._predict_all_actions(phi)
        total_flops = enc_flops + solve_flops
        actions = self.config.hypothesis.action_space
        uncond_losses = self.unconditional_mean_losses()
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
        existing = self._processed_steps.get(step_key)
        if existing is not None:
            if existing != step_fp:
                raise ValueError(f"Conflicting duplicate step_id {step.step_id.id!r}")
            return False

        self._validate_step_alignment(step)
        phi, _, _, _, enc_flops = _encode_snapshot(
            self.config.hypothesis.feature_specs,
            self.config.hypothesis.scaling_mode,
            tuple(self._scalers),
            step.context,
        )
        update_flops = enc_flops + self._apply_feedback_updates(step, phi)
        self._advance_scalers(step.context)
        self._fit_cutoff = (
            step.feedback_available_at
            if self._fit_cutoff is None
            else max(self._fit_cutoff, step.feedback_available_at)
        )
        self._processed_steps[step_key] = step_fp
        self._model_ops_count += update_flops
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

    def _apply_feedback_updates(self, step: ContextDecisionStep, phi: tuple[float, ...]) -> int:
        """Update sufficient statistics according to full-info or clipped-IPS bandit mode."""
        total_flops = 0
        gamma = self.config.forgetting_factor
        if step.feedback_mode == "full_information":
            for idx, entry in enumerate(step.feedback):
                if entry.status == "observed" and entry.loss is not None:
                    updated, flops = _update_action_state(self._action_states[idx], phi, float(entry.loss), 1.0, gamma)
                    self._action_states[idx] = updated
                    self._unconditional_hedge_losses[idx] = math.fsum(
                        (self._unconditional_hedge_losses[idx], float(entry.loss))
                    )
                    total_flops += flops
            return total_flops

        assert step.executed_action is not None and step.logged_propensity is not None
        exec_key = _ref_key(step.executed_action)
        eff_propensity = max(float(step.logged_propensity), float(self.config.propensity_clip_min))
        ips_weight = 1.0 / eff_propensity
        for idx, entry in enumerate(step.feedback):
            if _ref_key(entry.action) == exec_key and entry.status == "observed" and entry.loss is not None:
                updated, flops = _update_action_state(
                    self._action_states[idx], phi, float(entry.loss), ips_weight, gamma
                )
                self._action_states[idx] = updated
                self._unconditional_hedge_losses[idx] = math.fsum(
                    (self._unconditional_hedge_losses[idx], ips_weight * float(entry.loss))
                )
                total_flops += flops
                break
        return total_flops

    def _advance_scalers(self, snapshot: ContextSnapshot) -> None:
        """Advance causal Welford online scalers with observed feature values only."""
        by_key = {_ref_key(item.feature): item for item in snapshot.features}
        for idx, spec in enumerate(self.config.hypothesis.feature_specs):
            item = by_key.get(_ref_key(spec.feature))
            if item is not None and item.status == "observed" and item.value is not None:
                self._scalers[idx] = _update_welford(self._scalers[idx], float(item.value))

    def to_payload(self) -> ContextLearnerStatePayload:
        """Export complete deterministic learner state payload.

        Returns
        -------
        ContextLearnerStatePayload
            Versioned immutable snapshot of all owned sufficient statistics.
        """
        encoded_steps = tuple(
            f"{step_key}={self._processed_steps[step_key]}" for step_key in sorted(self._processed_steps)
        )
        return ContextLearnerStatePayload(
            schema_version=1,
            config_fingerprint=self.config.fingerprint,
            fit_cutoff=self._fit_cutoff,
            processed_steps=encoded_steps,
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
        if payload.config_fingerprint != config.fingerprint:
            raise ValueError("Payload configuration fingerprint does not match config")
        if len(payload.scaler_states) != len(config.hypothesis.feature_specs):
            raise ValueError("Checkpoint scaler count mismatches declared features")
        if len(payload.action_states) != len(config.hypothesis.action_space):
            raise ValueError("Checkpoint action state count mismatches action space")

        learner = cls(config)
        learner._fit_cutoff = payload.fit_cutoff
        learner._processed_steps = dict(entry.split("=", 1) for entry in payload.processed_steps)
        learner._scalers = list(payload.scaler_states)
        learner._action_states = list(payload.action_states)
        learner._unconditional_hedge_losses = list(payload.unconditional_hedge_losses)
        learner._model_ops_count = payload.model_ops_count
        return learner


def _step_selection_loss(
    step: ContextDecisionStep,
    selected_action: Reference,
    propensity_clip_min: float,
) -> float | None:
    """Compute realized loss (full-info) or clipped IPS loss (bandit) for a selection."""
    selected_key = _ref_key(selected_action)
    by_action = {_ref_key(entry.action): entry for entry in step.feedback}
    if step.feedback_mode == "full_information":
        entry = by_action.get(selected_key)
        if entry is None or entry.status != "observed" or entry.loss is None:
            return None
        return float(entry.loss)

    assert step.executed_action is not None and step.logged_propensity is not None
    if _ref_key(step.executed_action) != selected_key:
        return 0.0
    entry = by_action.get(selected_key)
    if entry is None or entry.status != "observed" or entry.loss is None:
        return None
    eff_prop = max(float(step.logged_propensity), float(propensity_clip_min))
    return float(entry.loss) / eff_prop


def _step_predictive_mse(
    step: ContextDecisionStep,
    predicted_losses: Sequence[float],
) -> tuple[float, int]:
    """Return ``(squared_error_sum, observed_count)`` across observed feedback entries."""
    sq_err = 0.0
    count = 0
    for entry, pred in zip(step.feedback, predicted_losses, strict=True):
        if entry.status == "observed" and entry.loss is not None:
            diff = pred - float(entry.loss)
            sq_err = math.fsum((sq_err, diff * diff))
            count += 1
    return sq_err, count


def _flush_eligible(
    learner: ContextConditionedLearner,
    pending: list[ContextDecisionStep],
    cutoff: Timestamp,
) -> list[ContextDecisionStep]:
    """Observe all pending steps with ``feedback_available_at <= cutoff``."""
    still_pending: list[ContextDecisionStep] = []
    for buffered in pending:
        if buffered.feedback_available_at <= cutoff:
            learner.observe(buffered)
        else:
            still_pending.append(buffered)
    return still_pending


def _argmax_weight_index(weights: tuple[Weight, ...]) -> int:
    """Return index of maximum mixture weight without loop closure capture."""
    return max(range(len(weights)), key=lambda idx: weights[idx].value)


def _run_arm_prequential(
    arm_id: str,
    config: ConditionalRidgeConfig,
    steps: Sequence[ContextDecisionStep],
) -> tuple[AblationArmSummary, list[ContextDecision], bool, Timestamp | None]:
    """Execute one chronological arm with strict delayed-feedback cutoff flushing."""
    learner = ContextConditionedLearner(config)
    pending: list[ContextDecisionStep] = []
    decisions: list[ContextDecision] = []
    sel_losses: list[float] = []
    mse_acc = [0.0, 0]
    audit_ok = True
    max_fit: Timestamp | None = None

    for step in steps:
        pending = _flush_eligible(learner, pending, step.decision_cutoff)
        decision = learner.predict(step.context, step.step_id)
        if decision.fit_cutoff is not None:
            audit_ok = audit_ok and (decision.fit_cutoff <= step.decision_cutoff)
            max_fit = decision.fit_cutoff if max_fit is None else max(max_fit, decision.fit_cutoff)
        decisions.append(decision)
        sel_loss = _step_selection_loss(step, decision.selected_action, config.propensity_clip_min)
        if sel_loss is not None:
            sel_losses.append(sel_loss)
        mse_step = _step_predictive_mse(step, [s.value for s in decision.predicted_losses])
        mse_acc[0] = math.fsum((mse_acc[0], mse_step[0]))
        mse_acc[1] += mse_step[1]
        pending.append(step)

    fallback = sum(int(d.reduced_to_context_free) for d in decisions)
    return (
        AblationArmSummary(
            schema_version=1,
            arm_id=arm_id,
            evaluated_steps=len(steps),
            mean_selected_loss=(math.fsum(sel_losses) / len(sel_losses)) if sel_losses else 0.0,
            mean_predictive_mse=(mse_acc[0] / mse_acc[1]) if mse_acc[1] > 0 else 0.0,
            cumulative_operational_cost_flops=learner.model_ops_count,
            effective_context_used_steps=len(decisions) - fallback,
            context_free_fallback_steps=fallback,
        ),
        decisions,
        audit_ok,
        max_fit,
    )


def _run_hedge_baseline(
    config: ConditionalRidgeConfig,
    steps: Sequence[ContextDecisionStep],
) -> AblationArmSummary:
    """Evaluate the unconditional Hedge comparator under the exact same delayed schedule."""
    learner = ContextConditionedLearner(config)
    pending: list[ContextDecisionStep] = []
    sel_losses: list[float] = []
    sq_err_total, mse_count = 0.0, 0
    actions = config.hypothesis.action_space

    for step in steps:
        pending = _flush_eligible(learner, pending, step.decision_cutoff)
        best_action = actions[_argmax_weight_index(learner.unconditional_hedge_weights())]
        sel_loss = _step_selection_loss(step, best_action, config.propensity_clip_min)
        if sel_loss is not None:
            sel_losses.append(sel_loss)
        step_sq, step_cnt = _step_predictive_mse(step, learner.unconditional_mean_losses())
        sq_err_total = math.fsum((sq_err_total, step_sq))
        mse_count += step_cnt
        pending.append(step)

    return AblationArmSummary(
        schema_version=1,
        arm_id="context_free_hedge",
        evaluated_steps=len(steps),
        mean_selected_loss=(math.fsum(sel_losses) / len(sel_losses)) if sel_losses else 0.0,
        mean_predictive_mse=(sq_err_total / mse_count) if mse_count > 0 else 0.0,
        cumulative_operational_cost_flops=len(steps) * len(actions) * 3,
        effective_context_used_steps=0,
        context_free_fallback_steps=len(steps),
    )


def _project_steps_for_features(
    steps: Sequence[ContextDecisionStep],
    kept_keys: set[str],
) -> list[ContextDecisionStep]:
    """Filter step context snapshots to a declared feature subset for ablation."""
    projected: list[ContextDecisionStep] = []
    for step in steps:
        kept_features = tuple(feat for feat in step.context.features if _ref_key(feat.feature) in kept_keys)
        new_snapshot = ContextSnapshot(
            schema_version=1,
            snapshot_id=step.context.snapshot_id,
            decision_cutoff=step.context.decision_cutoff,
            features=kept_features,
        )
        projected.append(
            ContextDecisionStep(
                schema_version=1,
                step_id=step.step_id,
                decision_cutoff=step.decision_cutoff,
                feedback_available_at=step.feedback_available_at,
                context=new_snapshot,
                feedback_mode=step.feedback_mode,
                executed_action=step.executed_action,
                logged_propensity=step.logged_propensity,
                feedback=step.feedback,
            )
        )
    return projected


def _subset_config(
    config: ConditionalRidgeConfig,
    kept_specs: tuple[ContextFeatureSpec, ...],
    suffix: str,
) -> ConditionalRidgeConfig:
    """Create a derived configuration keeping only ``kept_specs`` for ablation."""
    hyp = config.hypothesis
    derived_hyp = ContextHypothesis(
        schema_version=1,
        hypothesis=Reference(id=f"{hyp.hypothesis.id}-{suffix}", version=hyp.hypothesis.version),
        lineage=hyp.lineage,
        statement=hyp.statement,
        feature_specs=kept_specs,
        scaling_mode=hyp.scaling_mode,
        predictive_loss=hyp.predictive_loss,
        feedback_mode=hyp.feedback_mode,
        parameter_sharing=hyp.parameter_sharing,
        action_space=hyp.action_space,
        outcome_semantics=hyp.outcome_semantics,
        propensity_required=hyp.propensity_required,
        context_free_reduction_rule=hyp.context_free_reduction_rule,
    )
    return ConditionalRidgeConfig(
        schema_version=1,
        reference=Reference(id=f"{config.reference.id}-{suffix}", version=config.reference.version),
        hypothesis=derived_hyp,
        regularization=config.regularization,
        hedge_learning_rate=config.hedge_learning_rate,
        propensity_clip_min=config.propensity_clip_min,
        forgetting_factor=config.forgetting_factor,
        minimum_evidence_steps=config.minimum_evidence_steps,
    )


def _run_ablation_arms(
    config: ConditionalRidgeConfig,
    steps: Sequence[ContextDecisionStep],
) -> tuple[list[AblationArmSummary], bool]:
    """Run prospective leave-one-feature-out chronological ablations."""
    all_specs = config.hypothesis.feature_specs
    if len(all_specs) < 2:
        return [], True
    arms: list[AblationArmSummary] = []
    audit_ok = True
    for drop_idx, dropped in enumerate(all_specs):
        kept_specs = tuple(spec for idx, spec in enumerate(all_specs) if idx != drop_idx)
        kept_keys = {_ref_key(spec.feature) for spec in kept_specs}
        abl_cfg = _subset_config(config, kept_specs, f"drop-{dropped.feature.id}")
        abl_steps = _project_steps_for_features(steps, kept_keys)
        abl_summary, _, abl_audit, _ = _run_arm_prequential(f"ablated_drop_{dropped.feature.id}", abl_cfg, abl_steps)
        audit_ok = audit_ok and abl_audit
        arms.append(abl_summary)
    return arms, audit_ok


def _classify_disposition(
    evaluated_steps: int,
    minimum_evidence_steps: int,
    delta: float,
) -> EvidenceDisposition:
    """Classify conservative prequential evidence disposition."""
    if evaluated_steps < minimum_evidence_steps:
        return "insufficient_evidence"
    return "context_improved" if delta < -1e-9 else "no_skill_or_degraded"


def evaluate_context_prequential(
    config: ConditionalRidgeConfig,
    steps: Sequence[ContextDecisionStep],
) -> ContextEvaluationReport:
    """Run causal prequential comparison of context-conditioned vs baseline arms.

    Parameters
    ----------
    config : ConditionalRidgeConfig
        Frozen hypothesis and conditional ridge configuration.
    steps : sequence of ContextDecisionStep
        Chronologically ordered decision steps (non-decreasing ``decision_cutoff``).

    Returns
    -------
    ContextEvaluationReport
        Summary comparing ``context_conditioned``, ``context_free_unconditional``,
        ``context_free_hedge``, and prospective leave-one-feature-out ablations.

    Raises
    ------
    ValueError
        If ``steps`` is empty or not in non-decreasing ``decision_cutoff`` order.
    """
    config = ConditionalRidgeConfig.model_validate(config)
    validated_steps = [ContextDecisionStep.model_validate(step) for step in steps]
    if not validated_steps:
        raise ValueError("evaluate_context_prequential requires at least one chronological step")
    for prev, curr in zip(validated_steps, validated_steps[1:], strict=False):
        if curr.decision_cutoff < prev.decision_cutoff:
            raise ValueError("Decision steps must be ordered by non-decreasing decision_cutoff")

    ctx_summary, _, audit_ok, max_fit = _run_arm_prequential("context_conditioned", config, validated_steps)
    empty_cfg = _subset_config(config, (), "context-free")
    empty_steps = _project_steps_for_features(validated_steps, set())
    uncond_summary, _, uncond_audit, _ = _run_arm_prequential("context_free_unconditional", empty_cfg, empty_steps)
    ablation_arms, abl_audit = _run_ablation_arms(config, validated_steps)
    delta = ctx_summary.mean_selected_loss - uncond_summary.mean_selected_loss

    return ContextEvaluationReport(
        schema_version=1,
        hypothesis_fingerprint=config.hypothesis.fingerprint,
        config_fingerprint=config.fingerprint,
        feedback_mode=config.hypothesis.feedback_mode,
        evaluated_steps=len(validated_steps),
        max_fit_cutoff=max_fit,
        arms=(ctx_summary, uncond_summary, _run_hedge_baseline(empty_cfg, empty_steps), *ablation_arms),
        delta_vs_unconditional_loss=delta,
        evidence_disposition=_classify_disposition(len(validated_steps), config.minimum_evidence_steps, delta),
        fit_cutoff_audit_passed=audit_ok and uncond_audit and abl_audit,
    )


def audit_future_perturbation_invariance(
    config: ConditionalRidgeConfig,
    baseline_steps: Sequence[ContextDecisionStep],
    perturbed_steps: Sequence[ContextDecisionStep],
    split_cutoff: Timestamp,
) -> bool:
    """Verify decisions at or before ``split_cutoff`` are invariant to future edits.

    Parameters
    ----------
    config : ConditionalRidgeConfig
        Frozen hypothesis and learner configuration.
    baseline_steps : sequence of ContextDecisionStep
        Original chronological sequence.
    perturbed_steps : sequence of ContextDecisionStep
        Sequence identical up to ``split_cutoff`` with arbitrary future
        perturbations strictly after ``split_cutoff``.
    split_cutoff : Timestamp
        Cutoff timestamp separating prefix decisions from perturbed future steps.

    Returns
    -------
    bool
        ``True`` if every emitted decision with ``decision_cutoff <= split_cutoff``
        is byte-for-byte identical between both runs.
    """
    _, base_decisions, _, _ = _run_arm_prequential("baseline", config, baseline_steps)
    _, pert_decisions, _, _ = _run_arm_prequential("perturbed", config, perturbed_steps)
    base_prefix = [d.to_json() for d in base_decisions if d.decision_cutoff <= split_cutoff]
    pert_prefix = [d.to_json() for d in pert_decisions if d.decision_cutoff <= split_cutoff]
    return bool(base_prefix) and base_prefix == pert_prefix
