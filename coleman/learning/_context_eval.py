"""Prequential evaluation, chronological ablations, and future-perturbation audits (#375)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

from coleman.core.actions import Weight
from coleman.core.identity import Reference
from coleman.core.primitives import canonical_json
from coleman.core.temporal import Timestamp
from coleman.learning.context_contracts import (
    AblationArmSummary,
    ConditionalRidgeConfig,
    ContextDecision,
    ContextDecisionStep,
    ContextEvaluationReport,
    ContextFeatureSpec,
    ContextHypothesis,
    ContextSnapshot,
    EvidenceDisposition,
)

if TYPE_CHECKING:
    from coleman.learning.context_conditioned import ContextConditionedLearner

_STATUS_OBSERVED = "observed"
_MODE_FULL = "full_information"


def _ref_key(ref: Reference) -> str:
    """Return unambiguous collision-free canonical key for a versioned Reference."""
    return canonical_json([ref.id, ref.version])


def _step_selection_loss(
    step: ContextDecisionStep,
    selected_action: Reference,
    propensity_clip_min: float,
) -> float | None:
    """Compute realized loss (full-info) or clipped IPS loss (bandit) for a selection."""
    selected_key = _ref_key(selected_action)
    by_action = {_ref_key(entry.action): entry for entry in step.feedback}
    if step.feedback_mode == _MODE_FULL:
        entry = by_action.get(selected_key)
        if entry is None or entry.status != _STATUS_OBSERVED or entry.loss is None:
            return None
        return float(entry.loss)

    assert step.executed_action is not None and step.logged_propensity is not None
    exec_key = _ref_key(step.executed_action)
    exec_entry = by_action.get(exec_key)
    if exec_entry is None or exec_entry.status != _STATUS_OBSERVED or exec_entry.loss is None:
        return None
    if exec_key != selected_key:
        return 0.0
    eff_prop = max(float(step.logged_propensity), float(propensity_clip_min))
    return float(exec_entry.loss) / eff_prop


def _step_predictive_mse(
    step: ContextDecisionStep,
    predicted_losses: Sequence[float],
) -> tuple[float, int]:
    """Return ``(squared_error_sum, observed_count)`` across observed feedback entries."""
    sq_err = 0.0
    count = 0
    for entry, pred in zip(step.feedback, predicted_losses, strict=True):
        if entry.status == _STATUS_OBSERVED and entry.loss is not None:
            diff = pred - float(entry.loss)
            sq_err = math.fsum((sq_err, diff * diff))
            count += 1
    return sq_err, count


def _flush_eligible(
    learner: ContextConditionedLearner,
    pending: list[ContextDecisionStep],
    cutoff: Timestamp,
) -> list[ContextDecisionStep]:
    """Observe all pending steps with ``feedback_available_at <= cutoff`` in arrival order."""
    eligible: list[ContextDecisionStep] = []
    still_pending: list[ContextDecisionStep] = []
    for buffered in pending:
        if buffered.feedback_available_at <= cutoff:
            eligible.append(buffered)
        else:
            still_pending.append(buffered)
    eligible.sort(key=lambda s: (s.feedback_available_at, s.decision_cutoff, _ref_key(s.step_id)))
    for ready in eligible:
        learner.observe(ready)
    return still_pending


def _step_hedge_mixture_loss(
    step: ContextDecisionStep,
    weights: tuple[Weight, ...],
    propensity_clip_min: float,
) -> float | None:
    """Evaluate expected Hedge mixture loss (full-info) or weighted IPS loss (bandit)."""
    by_action = {_ref_key(entry.action): entry for entry in step.feedback}
    if step.feedback_mode == _MODE_FULL:
        terms: list[float] = []
        for weight in weights:
            entry = by_action.get(_ref_key(weight.member))
            if entry is None or entry.status != _STATUS_OBSERVED or entry.loss is None:
                return None
            terms.append(weight.value * float(entry.loss))
        return math.fsum(terms)

    assert step.executed_action is not None and step.logged_propensity is not None
    exec_key = _ref_key(step.executed_action)
    exec_entry = by_action.get(exec_key)
    if exec_entry is None or exec_entry.status != _STATUS_OBSERVED or exec_entry.loss is None:
        return None
    exec_weight = next((w.value for w in weights if _ref_key(w.member) == exec_key), 0.0)
    eff_prop = max(float(step.logged_propensity), float(propensity_clip_min))
    return exec_weight * float(exec_entry.loss) / eff_prop


def _new_learner(config: ConditionalRidgeConfig) -> ContextConditionedLearner:
    """Instantiate a fresh causal learner without circular top-level import."""
    import coleman.learning.context_conditioned as mod  # pylint: disable=import-outside-toplevel

    return mod.ContextConditionedLearner(config)


def _run_arm_prequential(
    arm_id: str,
    config: ConditionalRidgeConfig,
    steps: Sequence[ContextDecisionStep],
) -> tuple[AblationArmSummary, list[ContextDecision], list[float | None], bool, Timestamp | None]:
    """Execute one chronological arm with strict delayed-feedback cutoff flushing."""
    learner = _new_learner(config)
    pending: list[ContextDecisionStep] = []
    decisions: list[ContextDecision] = []
    step_losses: list[float | None] = []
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
        step_losses.append(_step_selection_loss(step, decision.selected_action, config.propensity_clip_min))
        mse_step = _step_predictive_mse(step, [s.value for s in decision.predicted_losses])
        mse_acc[0] = math.fsum((mse_acc[0], mse_step[0]))
        mse_acc[1] += mse_step[1]
        pending.append(step)

    observed = [val for val in step_losses if val is not None]
    fallback = sum(int(d.reduced_to_context_free) for d in decisions)
    return (
        AblationArmSummary(
            schema_version=1,
            arm_id=arm_id,
            evaluated_steps=len(steps),
            observed_outcome_steps=len(observed),
            mean_selected_loss=(math.fsum(observed) / len(observed)) if observed else None,
            mean_predictive_mse=(mse_acc[0] / mse_acc[1]) if mse_acc[1] > 0 else None,
            cumulative_operational_cost_flops=learner.model_ops_count,
            effective_context_used_steps=len(decisions) - fallback,
            context_free_fallback_steps=fallback,
        ),
        decisions,
        step_losses,
        audit_ok,
        max_fit,
    )


def _run_hedge_baseline(
    config: ConditionalRidgeConfig,
    steps: Sequence[ContextDecisionStep],
) -> AblationArmSummary:
    """Evaluate expected Hedge mixture loss under the exact same delayed schedule."""
    learner = _new_learner(config)
    pending: list[ContextDecisionStep] = []
    sel_losses: list[float] = []
    sq_err_total, mse_count = 0.0, 0
    actions = config.hypothesis.action_space

    for step in steps:
        pending = _flush_eligible(learner, pending, step.decision_cutoff)
        mix_loss = _step_hedge_mixture_loss(step, learner.unconditional_hedge_weights(), config.propensity_clip_min)
        if mix_loss is not None:
            sel_losses.append(mix_loss)
        step_sq, step_cnt = _step_predictive_mse(step, learner.unconditional_mean_losses())
        sq_err_total = math.fsum((sq_err_total, step_sq))
        mse_count += step_cnt
        pending.append(step)

    return AblationArmSummary(
        schema_version=1,
        arm_id="context_free_hedge",
        evaluated_steps=len(steps),
        observed_outcome_steps=len(sel_losses),
        mean_selected_loss=(math.fsum(sel_losses) / len(sel_losses)) if sel_losses else None,
        mean_predictive_mse=(sq_err_total / mse_count) if mse_count > 0 else None,
        cumulative_operational_cost_flops=learner.model_ops_count + len(steps) * len(actions) * 3,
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
        suffix = f"drop-{dropped.feature.id}-v{dropped.feature.version}"
        abl_cfg = _subset_config(config, kept_specs, suffix)
        abl_steps = _project_steps_for_features(steps, kept_keys)
        abl_summary, _, _, abl_audit, _ = _run_arm_prequential(
            f"ablated_drop_{dropped.feature.id}_v{dropped.feature.version}", abl_cfg, abl_steps
        )
        audit_ok = audit_ok and abl_audit
        arms.append(abl_summary)
    return arms, audit_ok


def _paired_loss_delta(
    ctx_losses: Sequence[float | None],
    uncond_losses: Sequence[float | None],
) -> tuple[int, float | None]:
    """Compute paired mean loss difference strictly over common observed steps."""
    diffs = [c - u for c, u in zip(ctx_losses, uncond_losses, strict=True) if c is not None and u is not None]
    if not diffs:
        return 0, None
    return len(diffs), math.fsum(diffs) / len(diffs)


def _classify_disposition(
    comparable_steps: int,
    minimum_evidence_steps: int,
    delta: float | None,
) -> EvidenceDisposition:
    """Classify conservative prequential evidence disposition."""
    if delta is None or comparable_steps < minimum_evidence_steps:
        return "insufficient_evidence"
    return "context_improved" if delta < -1e-9 else "no_skill_or_degraded"


def _validate_chronological_steps(
    config: ConditionalRidgeConfig,
    steps: Sequence[ContextDecisionStep],
) -> list[ContextDecisionStep]:
    """Validate steps, feedback alignment, unique step IDs, and non-decreasing cutoffs."""
    validated = [ContextDecisionStep.model_validate(step) for step in steps]
    if not validated:
        raise ValueError("evaluate_context_prequential requires at least one chronological step")
    hyp = config.hypothesis
    expected_actions = tuple(_ref_key(action) for action in hyp.action_space)
    seen_keys: set[str] = set()
    for step in validated:
        if step.feedback_mode != hyp.feedback_mode:
            raise ValueError(
                f"Step feedback_mode {step.feedback_mode!r} does not match hypothesis {hyp.feedback_mode!r}"
            )
        if tuple(_ref_key(entry.action) for entry in step.feedback) != expected_actions:
            raise ValueError("Step feedback actions must match hypothesis action_space exactly")
        key = _ref_key(step.step_id)
        if key in seen_keys:
            raise ValueError(f"Duplicate step_id {step.step_id.id!r} is rejected in prequential evaluation")
        seen_keys.add(key)
    for prev, curr in zip(validated, validated[1:], strict=False):
        if curr.decision_cutoff < prev.decision_cutoff:
            raise ValueError("Decision steps must be ordered by non-decreasing decision_cutoff")
    return validated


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
    validated_steps = _validate_chronological_steps(config, steps)
    ctx_run = _run_arm_prequential("context_conditioned", config, validated_steps)
    empty_cfg = _subset_config(config, (), "context-free")
    empty_steps = _project_steps_for_features(validated_steps, set())
    uncond_run = _run_arm_prequential("context_free_unconditional", empty_cfg, empty_steps)
    ablation_arms, abl_audit = _run_ablation_arms(config, validated_steps)
    comparable, delta = _paired_loss_delta(ctx_run[2], uncond_run[2])

    return ContextEvaluationReport(
        schema_version=1,
        hypothesis_fingerprint=config.hypothesis.fingerprint,
        config_fingerprint=config.fingerprint,
        feedback_mode=config.hypothesis.feedback_mode,
        evaluated_steps=len(validated_steps),
        comparable_outcome_steps=comparable,
        max_fit_cutoff=ctx_run[4],
        arms=(ctx_run[0], uncond_run[0], _run_hedge_baseline(empty_cfg, empty_steps), *ablation_arms),
        delta_vs_unconditional_loss=delta,
        evidence_disposition=_classify_disposition(comparable, config.minimum_evidence_steps, delta),
        fit_cutoff_audit_passed=ctx_run[3] and uncond_run[3] and abl_audit,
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
    _, base_decisions, _, _, _ = _run_arm_prequential("baseline", config, baseline_steps)
    _, pert_decisions, _, _, _ = _run_arm_prequential("perturbed", config, perturbed_steps)
    base_prefix = [d.to_json() for d in base_decisions if d.decision_cutoff <= split_cutoff]
    pert_prefix = [d.to_json() for d in pert_decisions if d.decision_cutoff <= split_cutoff]
    return bool(base_prefix) and base_prefix == pert_prefix
