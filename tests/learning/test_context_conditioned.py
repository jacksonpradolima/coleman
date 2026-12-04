"""Tests for causal context-conditioned learning and chronological feature contracts (#375)."""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from pydantic import ValidationError

from coleman.core.identity import Reference
from coleman.core.primitives import fingerprint
from coleman.core.units import UnitSemantics
from coleman.learning.context_conditioned import (
    CONTEXT_LEARNER_CODEC,
    ContextConditionedLearner,
    audit_future_perturbation_invariance,
    evaluate_context_prequential,
)
from coleman.learning.context_contracts import (
    ActionFeedbackEntry,
    ConditionalRidgeConfig,
    ContextDecisionStep,
    ContextEvaluationReport,
    ContextFeatureSpec,
    ContextFeatureValue,
    ContextHypothesis,
    ContextLearnerStatePayload,
    ContextSnapshot,
)
from coleman.objectives.bindings import DefinitionLineage
from coleman.state.contracts import AlgorithmState, StateBinding

ROOT = Path(__file__).parents[2]
GOLDEN_FIXTURE = ROOT / "tests" / "fixtures" / "learning" / "context_conditioned_v1.json"

QUEUE_UNIT = UnitSemantics(unit="1", meaning="ci-queue-depth-normalized-v1")
NOISE_UNIT = UnitSemantics(unit="1", meaning="irrelevant-noise-signal-v1")
LOSS_UNIT = UnitSemantics(unit="1", meaning="bounded-ci-latency-loss-v1")

ACT_FAST = Reference(id="action-fast-suite", version="1")
ACT_DEEP = Reference(id="action-deep-suite", version="1")
FEAT_QUEUE = Reference(id="ci-queue-depth", version="1")
FEAT_NOISE = Reference(id="irrelevant-noise", version="1")
T0 = datetime(2026, 6, 1, 12, 0, 0, tzinfo=UTC)


def _ts(minutes: int) -> datetime:
    """Return a deterministic UTC timestamp offset in minutes from T0."""
    return T0 + timedelta(minutes=minutes)


def _lineage() -> DefinitionLineage:
    """Return a deterministic definition lineage for test hypotheses."""
    return DefinitionLineage(
        source=Reference(id="coleman-public-tests", version="1"),
        source_fingerprint=fingerprint({"suite": "context-conditioned-v1"}),
        declared_at=T0,
        supersedes=None,
    )


def _make_config(
    *,
    feature_specs: tuple[ContextFeatureSpec, ...] | None = None,
    scaling_mode: str = "raw",
    feedback_mode: str = "full_information",
    regularization: float = 1.0,
    forgetting_factor: float = 1.0,
    minimum_evidence_steps: int = 10,
) -> ConditionalRidgeConfig:
    """Build a valid ConditionalRidgeConfig for tests."""
    specs = (
        feature_specs
        if feature_specs is not None
        else (
            ContextFeatureSpec(
                schema_version=1,
                feature=FEAT_QUEUE,
                unit_semantics=QUEUE_UNIT,
                origin="pre_decision_observable",
                missingness_policy="explicit_indicator_and_zero_centered",
            ),
        )
    )
    hyp = ContextHypothesis(
        schema_version=1,
        hypothesis=Reference(id="hyp-ci-context", version="1"),
        lineage=_lineage(),
        statement="ci-queue-depth-predicts-suite-loss",
        feature_specs=specs,
        scaling_mode=scaling_mode,  # type: ignore[arg-type]
        predictive_loss="squared_error_bounded_01",
        feedback_mode=feedback_mode,  # type: ignore[arg-type]
        parameter_sharing="per_action_disjoint",
        action_space=(ACT_FAST, ACT_DEEP),
        outcome_semantics=LOSS_UNIT,
        propensity_required=(feedback_mode == "selected_action_bandit"),
        context_free_reduction_rule="zero_context_equals_exact_unconditional_mean",
    )
    return ConditionalRidgeConfig(
        schema_version=1,
        reference=Reference(id="cfg-ci-context", version="1"),
        hypothesis=hyp,
        regularization=regularization,
        hedge_learning_rate=1.0,
        propensity_clip_min=0.1,
        forgetting_factor=forgetting_factor,
        minimum_evidence_steps=minimum_evidence_steps,
    )


def _full_info_step(
    idx: int,
    *,
    queue_val: float | None = 0.0,
    queue_status: str = "observed",
    noise_val: float | None = None,
    fast_loss: float = 0.2,
    deep_loss: float = 0.8,
    delay_minutes: int = 0,
) -> ContextDecisionStep:
    """Create a chronological full-information decision step."""
    cutoff = _ts(idx * 10)
    feats: list[ContextFeatureValue] = [
        ContextFeatureValue(
            feature=FEAT_QUEUE,
            unit_semantics=QUEUE_UNIT,
            status=queue_status,  # type: ignore[arg-type]
            value=queue_val if queue_status == "observed" else None,
            source_available_at=cutoff - timedelta(minutes=1),
            received_at=cutoff,
        )
    ]
    if noise_val is not None:
        feats.append(
            ContextFeatureValue(
                feature=FEAT_NOISE,
                unit_semantics=NOISE_UNIT,
                status="observed",
                value=noise_val,
                source_available_at=cutoff - timedelta(minutes=1),
                received_at=cutoff,
            )
        )
    snap = ContextSnapshot(
        schema_version=1,
        snapshot_id=Reference(id=f"snap-{idx}", version="1"),
        decision_cutoff=cutoff,
        features=tuple(feats),
    )
    return ContextDecisionStep(
        schema_version=1,
        step_id=Reference(id=f"step-{idx}", version="1"),
        decision_cutoff=cutoff,
        feedback_available_at=cutoff + timedelta(minutes=delay_minutes),
        context=snap,
        feedback_mode="full_information",
        feedback=(
            ActionFeedbackEntry(action=ACT_FAST, status="observed", loss=fast_loss),
            ActionFeedbackEntry(action=ACT_DEEP, status="observed", loss=deep_loss),
        ),
    )


def test_contract_rejects_leakage_whole_sample_scaling_and_bandit_panel() -> None:
    """Reject retrospective labels, whole-sample scaling, future features, and complete panels in bandit mode."""
    with pytest.raises(ValidationError, match="inadmissible origin"):
        ContextFeatureSpec(
            schema_version=1,
            feature=FEAT_QUEUE,
            unit_semantics=QUEUE_UNIT,
            origin="retrospective_regime_label",
        )

    with pytest.raises(ValidationError, match="inadmissible origin"):
        ContextFeatureSpec(
            schema_version=1,
            feature=FEAT_QUEUE,
            unit_semantics=QUEUE_UNIT,
            origin="post_decision_outcome",
        )

    with pytest.raises(ValidationError, match="Whole-sample scaling is rejected"):
        _make_config(scaling_mode="whole_sample_standardize")

    future_feat = ContextFeatureValue(
        feature=FEAT_QUEUE,
        unit_semantics=QUEUE_UNIT,
        status="observed",
        value=1.0,
        source_available_at=_ts(5),
        received_at=_ts(11),
    )
    snap_future_id = Reference(id="snap-future", version="1")
    cutoff_10 = _ts(10)
    with pytest.raises(ValidationError, match="exceeds decision cutoff"):
        ContextSnapshot(
            schema_version=1,
            snapshot_id=snap_future_id,
            decision_cutoff=cutoff_10,
            features=(future_feat,),
        )

    ts_9 = _ts(9)
    with pytest.raises(ValidationError, match="cannot precede source availability"):
        ContextFeatureValue(
            feature=FEAT_QUEUE,
            unit_semantics=QUEUE_UNIT,
            status="observed",
            value=1.0,
            source_available_at=cutoff_10,
            received_at=ts_9,
        )

    snap = ContextSnapshot(
        schema_version=1,
        snapshot_id=Reference(id="snap-panel", version="1"),
        decision_cutoff=cutoff_10,
        features=(
            ContextFeatureValue(
                feature=FEAT_QUEUE,
                unit_semantics=QUEUE_UNIT,
                status="observed",
                value=1.0,
                source_available_at=ts_9,
                received_at=cutoff_10,
            ),
        ),
    )
    panel_id = Reference(id="step-panel", version="1")
    panel_fb = (
        ActionFeedbackEntry(action=ACT_FAST, status="observed", loss=0.2),
        ActionFeedbackEntry(action=ACT_DEEP, status="observed", loss=0.7),
    )
    with pytest.raises(ValidationError, match="complete response panel"):
        ContextDecisionStep(
            schema_version=1,
            step_id=panel_id,
            decision_cutoff=cutoff_10,
            feedback_available_at=cutoff_10,
            context=snap,
            feedback_mode="selected_action_bandit",
            executed_action=ACT_FAST,
            logged_propensity=0.5,
            feedback=panel_fb,
        )

    prop_leak_id = Reference(id="step-prop-leak", version="1")
    with pytest.raises(ValidationError, match="must not carry a logged_propensity"):
        ContextDecisionStep(
            schema_version=1,
            step_id=prop_leak_id,
            decision_cutoff=cutoff_10,
            feedback_available_at=cutoff_10,
            context=snap,
            feedback_mode="full_information",
            logged_propensity=0.5,
            feedback=panel_fb,
        )

    with pytest.raises(ValidationError):
        ContextFeatureValue(
            feature=FEAT_QUEUE,
            unit_semantics=QUEUE_UNIT,
            status="observed",
            value=float("nan"),
            source_available_at=ts_9,
            received_at=cutoff_10,
        )
    future_schema = {
        "schema_version": 2,
        "snapshot_id": {"id": "s", "version": "1"},
        "decision_cutoff": cutoff_10.isoformat(),
        "features": [],
    }
    with pytest.raises(ValidationError):
        ContextSnapshot.model_validate(future_schema)


def test_independent_worked_arithmetic_and_exact_context_free_reduction() -> None:
    """Verify exact closed-form ridge arithmetic and exact zero-context reduction independently."""
    # Hand calculation for 1 raw feature, lambda = 2.0, two observed steps:
    # Step 0: x = 1.0, missing = 0.0 -> phi_0 = [1, 1, 0], y_fast = 0.2
    # Step 1: x = -1.0, missing = 0.0 -> phi_1 = [1, -1, 0], y_fast = 0.8
    # Gram X^T X = diag(2, 2, 0), + diag(0, 2, 2) -> A = diag(2, 4, 2)
    # RHS X^T y = [1.0, -0.6, 0.0] -> exact theta = [0.5, -0.15, 0.0]
    # At x = 2.0 -> pred = 0.5 + 2.0 * (-0.15) = 0.20
    # At x = 0.0 -> pred = 0.50 == exact unconditional mean (0.2 + 0.8) / 2
    cfg = _make_config(scaling_mode="raw", regularization=2.0)
    learner = ContextConditionedLearner(cfg)
    assert learner.observe(_full_info_step(0, queue_val=1.0, fast_loss=0.2, deep_loss=0.7)) is True
    assert learner.observe(_full_info_step(1, queue_val=-1.0, fast_loss=0.8, deep_loss=0.3)) is True

    query_x2 = ContextSnapshot(
        schema_version=1,
        snapshot_id=Reference(id="q-x2", version="1"),
        decision_cutoff=_ts(20),
        features=(
            ContextFeatureValue(
                feature=FEAT_QUEUE,
                unit_semantics=QUEUE_UNIT,
                status="observed",
                value=2.0,
                source_available_at=_ts(19),
                received_at=_ts(20),
            ),
        ),
    )
    dec_x2 = learner.predict(query_x2, Reference(id="q-step-2", version="1"))
    fast_pred = next(s.value for s in dec_x2.predicted_losses if s.action == ACT_FAST)
    assert math.isclose(fast_pred, 0.20, rel_tol=0.0, abs_tol=1e-12)
    assert dec_x2.reduced_to_context_free is False

    query_x0 = ContextSnapshot(
        schema_version=1,
        snapshot_id=Reference(id="q-x0", version="1"),
        decision_cutoff=_ts(30),
        features=(
            ContextFeatureValue(
                feature=FEAT_QUEUE,
                unit_semantics=QUEUE_UNIT,
                status="observed",
                value=0.0,
                source_available_at=_ts(29),
                received_at=_ts(30),
            ),
        ),
    )
    dec_x0 = learner.predict(query_x0, Reference(id="q-step-3", version="1"))
    fast_zero = next(s.value for s in dec_x0.predicted_losses if s.action == ACT_FAST)
    deep_zero = next(s.value for s in dec_x0.predicted_losses if s.action == ACT_DEEP)
    assert dec_x0.reduced_to_context_free is True
    assert math.isclose(fast_zero, 0.50, rel_tol=0.0, abs_tol=1e-12)
    assert math.isclose(deep_zero, 0.50, rel_tol=0.0, abs_tol=1e-12)


def test_relevant_vs_irrelevant_context_and_prospective_ablation() -> None:
    """Relevant context improves loss and ablation identifies it; irrelevant context retains no-skill."""
    two_specs = (
        ContextFeatureSpec(schema_version=1, feature=FEAT_QUEUE, unit_semantics=QUEUE_UNIT),
        ContextFeatureSpec(schema_version=1, feature=FEAT_NOISE, unit_semantics=NOISE_UNIT),
    )
    cfg = _make_config(
        feature_specs=two_specs,
        scaling_mode="causal_online_standardize",
        regularization=1.0,
        minimum_evidence_steps=12,
    )

    relevant_steps = [
        _full_info_step(
            i,
            queue_val=1.0 if i % 2 == 0 else -1.0,
            noise_val=((i * 7) % 5) - 2.0,
            fast_loss=0.1 if i % 2 == 0 else 0.9,
            deep_loss=0.9 if i % 2 == 0 else 0.1,
            delay_minutes=5,
        )
        for i in range(24)
    ]
    report = evaluate_context_prequential(cfg, relevant_steps)
    assert report.fit_cutoff_audit_passed is True
    assert report.evidence_disposition == "context_improved"
    assert report.delta_vs_unconditional_loss is not None
    assert report.delta_vs_unconditional_loss < -0.15
    arms = {arm.arm_id: arm for arm in report.arms}
    ctx_loss = arms["context_conditioned"].mean_selected_loss
    uncond_loss = arms["context_free_unconditional"].mean_selected_loss
    abl_loss = arms["ablated_drop_ci-queue-depth_v1"].mean_selected_loss
    assert ctx_loss is not None
    assert uncond_loss is not None
    assert abl_loss is not None
    assert ctx_loss < uncond_loss
    assert abl_loss > ctx_loss
    assert arms["context_conditioned"].cumulative_operational_cost_flops > 0

    irrelevant_steps = [
        _full_info_step(
            i,
            queue_val=float((i % 3) - 1),
            noise_val=float(((i * 3) % 5) - 2),
            fast_loss=0.2,
            deep_loss=0.8,
        )
        for i in range(20)
    ]
    no_skill = evaluate_context_prequential(cfg, irrelevant_steps)
    assert no_skill.evidence_disposition == "no_skill_or_degraded"
    assert no_skill.delta_vs_unconditional_loss is not None
    assert no_skill.delta_vs_unconditional_loss >= -1e-9


def test_changed_scale_drift_and_missing_features() -> None:
    """Causal online standardization handles 1000x rescaling; drift and missingness behave honestly."""
    cfg_std = _make_config(scaling_mode="causal_online_standardize", regularization=1.0, minimum_evidence_steps=10)
    steps_1x = [
        _full_info_step(
            i,
            queue_val=1.0 if i % 2 == 0 else -1.0,
            fast_loss=0.1 if i % 2 == 0 else 0.9,
            deep_loss=0.9 if i % 2 == 0 else 0.1,
        )
        for i in range(16)
    ]
    steps_1000x = [
        _full_info_step(
            i,
            queue_val=1000.0 if i % 2 == 0 else -1000.0,
            fast_loss=0.1 if i % 2 == 0 else 0.9,
            deep_loss=0.9 if i % 2 == 0 else 0.1,
        )
        for i in range(16)
    ]
    rep_1x = evaluate_context_prequential(cfg_std, steps_1x)
    rep_1000x = evaluate_context_prequential(cfg_std, steps_1000x)
    assert rep_1x.arms[0].mean_selected_loss is not None
    assert rep_1000x.arms[0].mean_selected_loss is not None
    assert math.isclose(
        rep_1x.arms[0].mean_selected_loss,
        rep_1000x.arms[0].mean_selected_loss,
        rel_tol=0.0,
        abs_tol=1e-12,
    )

    drift_steps = [
        _full_info_step(
            i,
            queue_val=1.0 if i % 2 == 0 else -1.0,
            fast_loss=(0.1 if i % 2 == 0 else 0.9) if i < 12 else (0.9 if i % 2 == 0 else 0.1),
            deep_loss=(0.9 if i % 2 == 0 else 0.1) if i < 12 else (0.1 if i % 2 == 0 else 0.9),
        )
        for i in range(30)
    ]
    rep_static = evaluate_context_prequential(_make_config(forgetting_factor=1.0), drift_steps)
    rep_forget = evaluate_context_prequential(_make_config(forgetting_factor=0.75), drift_steps)
    assert rep_forget.arms[0].mean_selected_loss is not None
    assert rep_static.arms[0].mean_selected_loss is not None
    assert rep_forget.arms[0].mean_selected_loss < rep_static.arms[0].mean_selected_loss

    missing_step = _full_info_step(0, queue_val=None, queue_status="unavailable", fast_loss=0.3, deep_loss=0.7)
    learner_ind = ContextConditionedLearner(_make_config())
    dec = learner_ind.predict(missing_step.context, missing_step.step_id)
    assert len(dec.missing_feature_ids) == 1
    assert dec.used_feature_ids == ()
    assert dec.reduced_to_context_free is False

    strict_spec = (
        ContextFeatureSpec(
            schema_version=1,
            feature=FEAT_QUEUE,
            unit_semantics=QUEUE_UNIT,
            missingness_policy="reject_missing",
        ),
    )
    learner_strict = ContextConditionedLearner(_make_config(feature_specs=strict_spec))
    with pytest.raises(ValueError, match="reject_missing"):
        learner_strict.predict(missing_step.context, missing_step.step_id)


def test_future_perturbation_invariance_and_model_fit_cutoff_audit() -> None:
    """Future perturbations after split_cutoff cannot alter any earlier decision."""
    cfg = _make_config(scaling_mode="causal_online_standardize", regularization=1.0)
    baseline = [
        _full_info_step(
            i,
            queue_val=float(i % 4) - 1.5,
            fast_loss=0.15 if i % 2 == 0 else 0.85,
            deep_loss=0.85 if i % 2 == 0 else 0.15,
            delay_minutes=15,
        )
        for i in range(16)
    ]
    split = _ts(70)
    perturbed = [
        step
        if step.decision_cutoff <= split
        else _full_info_step(
            i,
            queue_val=999.0,
            fast_loss=0.99,
            deep_loss=0.01,
            delay_minutes=0,
        )
        for i, step in enumerate(baseline)
    ]
    assert audit_future_perturbation_invariance(cfg, baseline, perturbed, split) is True

    learner = ContextConditionedLearner(cfg)
    learner.observe(baseline[5])
    with pytest.raises(ValueError, match="Retroactive prediction rejected"):
        learner.predict(baseline[2].context, baseline[2].step_id)


def test_selected_action_bandit_partial_feedback_no_full_info_access() -> None:
    """Selected-action bandit mode updates only executed action with clipped IPS."""
    cfg = _make_config(feedback_mode="selected_action_bandit", scaling_mode="raw", regularization=1.0)
    steps: list[ContextDecisionStep] = []
    for i in range(20):
        cutoff = _ts(i * 10)
        q = 1.0 if i % 2 == 0 else -1.0
        executed = ACT_FAST if (i // 2) % 2 == 0 else ACT_DEEP
        true_fast = 0.1 if q > 0 else 0.9
        true_deep = 0.9 if q > 0 else 0.1
        snap = ContextSnapshot(
            schema_version=1,
            snapshot_id=Reference(id=f"b-snap-{i}", version="1"),
            decision_cutoff=cutoff,
            features=(
                ContextFeatureValue(
                    feature=FEAT_QUEUE,
                    unit_semantics=QUEUE_UNIT,
                    status="observed",
                    value=q,
                    source_available_at=cutoff - timedelta(minutes=1),
                    received_at=cutoff,
                ),
            ),
        )
        entries = (
            ActionFeedbackEntry(
                action=ACT_FAST,
                status="observed" if executed == ACT_FAST else "unobserved",
                loss=true_fast if executed == ACT_FAST else None,
            ),
            ActionFeedbackEntry(
                action=ACT_DEEP,
                status="observed" if executed == ACT_DEEP else "unobserved",
                loss=true_deep if executed == ACT_DEEP else None,
            ),
        )
        steps.append(
            ContextDecisionStep(
                schema_version=1,
                step_id=Reference(id=f"b-step-{i}", version="1"),
                decision_cutoff=cutoff,
                feedback_available_at=cutoff,
                context=snap,
                feedback_mode="selected_action_bandit",
                executed_action=executed,
                logged_propensity=0.5,
                feedback=entries,
            )
        )
    report = evaluate_context_prequential(cfg, steps)
    assert report.feedback_mode == "selected_action_bandit"
    assert report.fit_cutoff_audit_passed is True
    assert report.evaluated_steps == 20


def test_idempotency_checkpoint_recovery_and_concurrent_isolation() -> None:
    """Verify duplicate delivery idempotency, checkpoint continuation, and thread isolation."""
    cfg = _make_config(scaling_mode="causal_online_standardize", regularization=1.5)
    steps = [
        _full_info_step(
            i,
            queue_val=float(i) - 3.0,
            fast_loss=0.2 if i % 2 == 0 else 0.8,
            deep_loss=0.8 if i % 2 == 0 else 0.2,
        )
        for i in range(10)
    ]

    full = ContextConditionedLearner(cfg)
    for step in steps[:6]:
        assert full.observe(step) is True
    assert full.observe(steps[5]) is False
    conflict = _full_info_step(5, queue_val=99.0, fast_loss=0.1, deep_loss=0.9)
    with pytest.raises(ValueError, match="Conflicting duplicate step_id"):
        full.observe(conflict)

    checkpoint = full.to_algorithm_state(Reference(id="owner-ctx", version="1"))
    restored_env = AlgorithmState[ContextLearnerStatePayload].from_json(checkpoint.to_json())
    resumed = ContextConditionedLearner.from_algorithm_state(cfg, restored_env)

    for step in steps[6:]:
        d_full = full.predict(step.context, step.step_id)
        d_res = resumed.predict(step.context, step.step_id)
        assert d_full.to_json() == d_res.to_json()
        full.observe(step)
        resumed.observe(step)

    other_cfg = _make_config(scaling_mode="causal_online_standardize", regularization=9.0)
    with pytest.raises(ValueError, match="fingerprint"):
        ContextConditionedLearner.from_algorithm_state(other_cfg, checkpoint)

    bad_codec = AlgorithmState[ContextLearnerStatePayload](
        schema_version=1,
        binding=StateBinding(
            owner=checkpoint.binding.owner,
            implementation=checkpoint.binding.implementation,
            state_codec=Reference(id="unknown-codec", version="1"),
            configuration_fingerprint=checkpoint.binding.configuration_fingerprint,
        ),
        payload=checkpoint.payload,
    )
    assert CONTEXT_LEARNER_CODEC.id == "context-conditioned-ridge-state"
    with pytest.raises(ValueError, match="Unsupported context learner codec"):
        ContextConditionedLearner.from_algorithm_state(cfg, bad_codec)

    def _run_once(_: int) -> str:
        return evaluate_context_prequential(cfg, steps).to_json()

    with ThreadPoolExecutor(max_workers=4) as pool:
        outputs = list(pool.map(_run_once, range(4)))
    assert len(set(outputs)) == 1


def test_versioned_golden_fixture_roundtrip() -> None:
    """Verify deterministic golden fixture round-trip and exact fingerprint stability."""
    raw = GOLDEN_FIXTURE.read_text(encoding="utf-8")
    payload = json.loads(raw)
    report = ContextEvaluationReport.from_json(json.dumps(payload["report"]))
    assert report.fingerprint == payload["expected_report_fingerprint"]

    cfg = ConditionalRidgeConfig.model_validate(payload["config"])
    steps = [ContextDecisionStep.model_validate(item) for item in payload["steps"]]
    recomputed = evaluate_context_prequential(cfg, steps)
    assert recomputed.to_json() == report.to_json()
    assert recomputed.fingerprint == payload["expected_report_fingerprint"]


def test_cold_import_boundary_and_installed_wheel_partial_feedback(tmp_path: Path) -> None:
    """Verify cold import boundary and noneditable wheel execution with partial feedback."""
    uv = shutil.which("uv")
    assert uv is not None
    environment = {key: value for key, value in os.environ.items() if key not in {"PYTHONPATH", "PYTHONHOME"}}
    environment.update(UV_OFFLINE="1", UV_NO_INDEX="1", UV_NO_PROGRESS="1", UV_LINK_MODE="copy")

    script = (
        "import sys; "
        "from coleman.learning.context_conditioned import ContextConditionedLearner, evaluate_context_prequential; "
        "blocked = [m for m in ('numpy','scipy','polars','coleman.cli','coleman.policy') if m in sys.modules]; "
        "assert not blocked, blocked; "
        "print('OK')"
    )
    res = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=True)
    assert "OK" in res.stdout

    dist_dir = tmp_path / "dist"
    venv_dir = tmp_path / "venv"
    outside = tmp_path / "outside"
    outside.mkdir()
    assert not outside.is_relative_to(ROOT)

    subprocess.run(
        [uv, "build", "--offline", "--no-build-isolation", "--wheel", "--out-dir", str(dist_dir)],
        cwd=ROOT,
        env=environment,
        check=True,
        capture_output=True,
        text=True,
    )
    wheels = list(dist_dir.glob("coleman-*.whl"))
    assert len(wheels) == 1
    subprocess.run(
        [uv, "venv", str(venv_dir), "--python", sys.executable], env=environment, check=True, capture_output=True
    )
    venv_python = venv_dir / "bin" / "python"
    subprocess.run(
        [uv, "pip", "install", "--offline", "--no-index", "--no-deps", "--python", str(venv_python), str(wheels[0])],
        env=environment,
        check=True,
        capture_output=True,
    )

    installed_script = (
        "import sys; "
        "from datetime import UTC, datetime, timedelta; "
        "from pathlib import Path; "
        "sys.path.append(sys.argv[1]); "
        "import coleman.learning.context_conditioned as mod; "
        "mod_path = Path(mod.__file__).resolve(); "
        "assert mod_path.is_relative_to(Path(sys.argv[2]).resolve()), mod_path; "
        "assert not mod_path.is_relative_to(Path(sys.argv[3]).resolve()), mod_path; "
        "from coleman.core.identity import Reference; "
        "from coleman.core.primitives import fingerprint; "
        "from coleman.core.units import UnitSemantics; "
        "from coleman.objectives.bindings import DefinitionLineage; "
        "from coleman.learning.context_contracts import ("
        "ActionFeedbackEntry, ConditionalRidgeConfig, ContextDecisionStep, "
        "ContextFeatureSpec, ContextFeatureValue, ContextHypothesis, ContextSnapshot); "
        "u = UnitSemantics(unit='1', meaning='installed-feature-v1'); "
        "lu = UnitSemantics(unit='1', meaning='installed-loss-v1'); "
        "a0, a1 = Reference(id='route-a', version='1'), Reference(id='route-b', version='1'); "
        "f0 = Reference(id='prompt-len', version='1'); "
        "t0 = datetime(2026, 6, 1, 12, 0, tzinfo=UTC); "
        "hyp = ContextHypothesis("
        "schema_version=1, "
        "hypothesis=Reference(id='h-inst', version='1'), "
        "lineage=DefinitionLineage(source=Reference(id='smoke', version='1'), "
        "source_fingerprint=fingerprint({'smoke': 1}), declared_at=t0, supersedes=None), "
        "statement='installed-bandit-smoke', "
        "feature_specs=(ContextFeatureSpec(schema_version=1, feature=f0, unit_semantics=u),), "
        "scaling_mode='causal_online_standardize', predictive_loss='squared_error_bounded_01', "
        "feedback_mode='selected_action_bandit', parameter_sharing='per_action_disjoint', "
        "action_space=(a0, a1), outcome_semantics=lu, propensity_required=True, "
        "context_free_reduction_rule='zero_context_equals_unconditional'); "
        "cfg = ConditionalRidgeConfig(schema_version=1, reference=Reference(id='c-inst', version='1'), "
        "hypothesis=hyp, regularization=1.0, hedge_learning_rate=1.0, minimum_evidence_steps=2); "
        "steps = [ContextDecisionStep("
        "schema_version=1, "
        "step_id=Reference(id=f's-{i}', version='1'), decision_cutoff=t0 + timedelta(minutes=i), "
        "feedback_available_at=t0 + timedelta(minutes=i), "
        "context=ContextSnapshot(schema_version=1, snapshot_id=Reference(id=f'sn-{i}', version='1'), "
        "decision_cutoff=t0 + timedelta(minutes=i), "
        "features=(ContextFeatureValue(feature=f0, unit_semantics=u, status='observed', value=float(i), "
        "source_available_at=t0 + timedelta(minutes=i), received_at=t0 + timedelta(minutes=i)),)), "
        "feedback_mode='selected_action_bandit', executed_action=a0 if i % 2 == 0 else a1, "
        "logged_propensity=0.5, feedback=("
        "ActionFeedbackEntry(action=a0, status='observed' if i % 2 == 0 else 'unobserved', "
        "loss=0.2 if i % 2 == 0 else None), "
        "ActionFeedbackEntry(action=a1, status='observed' if i % 2 == 1 else 'unobserved', "
        "loss=0.8 if i % 2 == 1 else None))) "
        "for i in range(4)]; "
        "rep = mod.evaluate_context_prequential(cfg, steps); "
        "assert rep.fit_cutoff_audit_passed and rep.evaluated_steps == 4; "
        "print('INSTALLED_OK')"
    )
    site_pkgs = next(p for p in sys.path if p.endswith("site-packages"))
    out = subprocess.run(
        [str(venv_python), "-c", installed_script, site_pkgs, str(venv_dir), str(ROOT)],
        cwd=outside,
        env={"PATH": ""},
        capture_output=True,
        text=True,
        check=True,
    )
    assert "INSTALLED_OK" in out.stdout


def test_additional_contract_and_runtime_guard_branches() -> None:
    """Exercise remaining contract, alignment, unit, negative, and evidence-threshold guards."""
    t_zero = _ts(0)
    with pytest.raises(ValidationError, match="requires a finite numeric value"):
        ContextFeatureValue(
            feature=FEAT_QUEUE,
            unit_semantics=QUEUE_UNIT,
            status="observed",
            value=None,
            source_available_at=t_zero,
            received_at=t_zero,
        )
    with pytest.raises(ValidationError, match="must have value=None"):
        ContextFeatureValue(
            feature=FEAT_QUEUE,
            unit_semantics=QUEUE_UNIT,
            status="unknown",
            value=0.0,
            source_available_at=t_zero,
            received_at=t_zero,
        )
    feat = ContextFeatureValue(
        feature=FEAT_QUEUE,
        unit_semantics=QUEUE_UNIT,
        status="observed",
        value=1.0,
        source_available_at=t_zero,
        received_at=t_zero,
    )
    dup_id = Reference(id="dup", version="1")
    with pytest.raises(ValidationError, match="at most one value per versioned feature"):
        ContextSnapshot(
            schema_version=1,
            snapshot_id=dup_id,
            decision_cutoff=t_zero,
            features=(feat, feat),
        )

    lin = _lineage()
    bad_h1 = Reference(id="h-bad", version="1")
    with pytest.raises(ValidationError, match="requires propensity_required=True"):
        ContextHypothesis(
            schema_version=1,
            hypothesis=bad_h1,
            lineage=lin,
            statement="bad-bandit-propensity",
            feature_specs=(),
            scaling_mode="raw",
            predictive_loss="squared_error_bounded_01",
            feedback_mode="selected_action_bandit",
            parameter_sharing="per_action_disjoint",
            action_space=(ACT_FAST, ACT_DEEP),
            outcome_semantics=LOSS_UNIT,
            propensity_required=False,
            context_free_reduction_rule="zero_context",
        )
    bad_h2 = Reference(id="h-bad2", version="1")
    with pytest.raises(ValidationError, match="must not declare propensity_required=True"):
        ContextHypothesis(
            schema_version=1,
            hypothesis=bad_h2,
            lineage=lin,
            statement="bad-full-propensity",
            feature_specs=(),
            scaling_mode="raw",
            predictive_loss="squared_error_bounded_01",
            feedback_mode="full_information",
            parameter_sharing="per_action_disjoint",
            action_space=(ACT_FAST, ACT_DEEP),
            outcome_semantics=LOSS_UNIT,
            propensity_required=True,
            context_free_reduction_rule="zero_context",
        )
    with pytest.raises(ValidationError, match="finite loss in"):
        ActionFeedbackEntry(action=ACT_FAST, status="observed", loss=1.5)
    with pytest.raises(ValidationError, match="must have loss=None"):
        ActionFeedbackEntry(action=ACT_FAST, status="unobserved", loss=0.1)

    t_5, t_9, t_10, t_20 = _ts(5), _ts(9), _ts(10), _ts(20)
    snap = ContextSnapshot(
        schema_version=1, snapshot_id=Reference(id="s1", version="1"), decision_cutoff=t_10, features=(feat,)
    )
    full_fb = (
        ActionFeedbackEntry(action=ACT_FAST, status="observed", loss=0.2),
        ActionFeedbackEntry(action=ACT_DEEP, status="observed", loss=0.8),
    )
    st1 = Reference(id="st", version="1")
    with pytest.raises(ValidationError, match="Feedback availability cannot precede"):
        ContextDecisionStep(
            schema_version=1,
            step_id=st1,
            decision_cutoff=t_10,
            feedback_available_at=t_5,
            context=snap,
            feedback_mode="full_information",
            feedback=full_fb,
        )
    st2 = Reference(id="st2", version="1")
    with pytest.raises(ValidationError, match="must match ContextDecisionStep"):
        ContextDecisionStep(
            schema_version=1,
            step_id=st2,
            decision_cutoff=t_20,
            feedback_available_at=t_20,
            context=snap,
            feedback_mode="full_information",
            feedback=full_fb,
        )
    st3 = Reference(id="st3", version="1")
    wrong_exec_fb = (
        ActionFeedbackEntry(action=ACT_FAST, status="unobserved", loss=None),
        ActionFeedbackEntry(action=ACT_DEEP, status="observed", loss=0.3),
    )
    with pytest.raises(ValidationError, match="must belong to executed_action"):
        ContextDecisionStep(
            schema_version=1,
            step_id=st3,
            decision_cutoff=t_10,
            feedback_available_at=t_10,
            context=snap,
            feedback_mode="selected_action_bandit",
            executed_action=ACT_FAST,
            logged_propensity=0.5,
            feedback=wrong_exec_fb,
        )

    nonneg_spec = (
        ContextFeatureSpec(
            schema_version=1,
            feature=FEAT_QUEUE,
            unit_semantics=QUEUE_UNIT,
            allow_negative=False,
        ),
    )
    learner = ContextConditionedLearner(_make_config(feature_specs=nonneg_spec))
    bad_unit_snap = ContextSnapshot(
        schema_version=1,
        snapshot_id=Reference(id="bad-u", version="1"),
        decision_cutoff=t_10,
        features=(
            ContextFeatureValue(
                feature=FEAT_QUEUE,
                unit_semantics=NOISE_UNIT,
                status="observed",
                value=1.0,
                source_available_at=t_9,
                received_at=t_10,
            ),
        ),
    )
    p1 = Reference(id="p1", version="1")
    with pytest.raises(ValueError, match="unit mismatch"):
        learner.predict(bad_unit_snap, p1)

    neg_snap = ContextSnapshot(
        schema_version=1,
        snapshot_id=Reference(id="neg", version="1"),
        decision_cutoff=t_10,
        features=(
            ContextFeatureValue(
                feature=FEAT_QUEUE,
                unit_semantics=QUEUE_UNIT,
                status="observed",
                value=-1.0,
                source_available_at=t_9,
                received_at=t_10,
            ),
        ),
    )
    p2 = Reference(id="p2", version="1")
    with pytest.raises(ValueError, match="allow_negative=False"):
        learner.predict(neg_snap, p2)

    undecl_snap = ContextSnapshot(
        schema_version=1,
        snapshot_id=Reference(id="und", version="1"),
        decision_cutoff=t_10,
        features=(
            ContextFeatureValue(
                feature=FEAT_NOISE,
                unit_semantics=NOISE_UNIT,
                status="observed",
                value=1.0,
                source_available_at=t_9,
                received_at=t_10,
            ),
        ),
    )
    p3 = Reference(id="p3", version="1")
    with pytest.raises(ValueError, match="undeclared feature"):
        learner.predict(undecl_snap, p3)

    cfg = _make_config(minimum_evidence_steps=10)
    with pytest.raises(ValueError, match="at least one chronological step"):
        evaluate_context_prequential(cfg, [])
    s0 = _full_info_step(0)
    s1 = _full_info_step(1)
    with pytest.raises(ValueError, match="non-decreasing decision_cutoff"):
        evaluate_context_prequential(cfg, [s1, s0])
    rep_small = evaluate_context_prequential(cfg, [s0, s1])
    assert rep_small.evidence_disposition == "insufficient_evidence"


def test_peer_review_regressions_unsupported_modes_checkpoint_dims_and_bandit_unavailable() -> None:
    """Regressions for H1 (unsupported hypothesis assumptions), M1 (checkpoint dims), and L1 (unavailable bandit)."""
    lin = _lineage()
    spec = (ContextFeatureSpec(schema_version=1, feature=FEAT_QUEUE, unit_semantics=QUEUE_UNIT),)
    cfg_ref = Reference(id="cfg-unsup", version="1")

    hyp_logistic = ContextHypothesis(
        schema_version=1,
        hypothesis=Reference(id="h-log", version="1"),
        lineage=lin,
        statement="logistic-loss-declared",
        feature_specs=spec,
        scaling_mode="raw",
        predictive_loss="logistic_log_loss_01",
        feedback_mode="full_information",
        parameter_sharing="per_action_disjoint",
        action_space=(ACT_FAST, ACT_DEEP),
        outcome_semantics=LOSS_UNIT,
        propensity_required=False,
        context_free_reduction_rule="zero_context",
    )
    with pytest.raises(ValidationError, match="supports predictive_loss"):
        ConditionalRidgeConfig(
            schema_version=1,
            reference=cfg_ref,
            hypothesis=hyp_logistic,
            regularization=1.0,
            hedge_learning_rate=1.0,
        )

    hyp_shared = ContextHypothesis(
        schema_version=1,
        hypothesis=Reference(id="h-sh", version="1"),
        lineage=lin,
        statement="shared-features-declared",
        feature_specs=spec,
        scaling_mode="raw",
        predictive_loss="squared_error_bounded_01",
        feedback_mode="full_information",
        parameter_sharing="shared_action_features",
        action_space=(ACT_FAST, ACT_DEEP),
        outcome_semantics=LOSS_UNIT,
        propensity_required=False,
        context_free_reduction_rule="zero_context",
    )
    with pytest.raises(ValidationError, match="shared_action_features"):
        ConditionalRidgeConfig(
            schema_version=1,
            reference=cfg_ref,
            hypothesis=hyp_shared,
            regularization=1.0,
            hedge_learning_rate=1.0,
        )

    hyp_intercept = ContextHypothesis(
        schema_version=1,
        hypothesis=Reference(id="h-int", version="1"),
        lineage=lin,
        statement="intercept-only-with-features",
        feature_specs=spec,
        scaling_mode="raw",
        predictive_loss="squared_error_bounded_01",
        feedback_mode="full_information",
        parameter_sharing="unconditional_intercept_only",
        action_space=(ACT_FAST, ACT_DEEP),
        outcome_semantics=LOSS_UNIT,
        propensity_required=False,
        context_free_reduction_rule="zero_context",
    )
    with pytest.raises(ValidationError, match="requires empty feature_specs"):
        ConditionalRidgeConfig(
            schema_version=1,
            reference=cfg_ref,
            hypothesis=hyp_intercept,
            regularization=1.0,
            hedge_learning_rate=1.0,
        )

    cfg = _make_config()
    learner = ContextConditionedLearner(cfg)
    ckpt = learner.to_algorithm_state(Reference(id="own", version="1"))

    bad_hedge_payload = ckpt.payload.model_copy(update={"unconditional_hedge_losses": ()})
    bad_hedge_state = AlgorithmState[ContextLearnerStatePayload](
        schema_version=1, binding=ckpt.binding, payload=bad_hedge_payload
    )
    with pytest.raises(ValueError, match="unconditional_hedge_losses"):
        ContextConditionedLearner.from_algorithm_state(cfg, bad_hedge_state)

    bad_action = ckpt.payload.action_states[0].model_copy(update={"gram_matrix": ((0.0,),), "rhs_vector": (0.0,)})
    bad_gram_payload = ckpt.payload.model_copy(update={"action_states": (bad_action, ckpt.payload.action_states[1])})
    bad_gram_state = AlgorithmState[ContextLearnerStatePayload](
        schema_version=1, binding=ckpt.binding, payload=bad_gram_payload
    )
    with pytest.raises(ValueError, match="Gram/RHS dimensions"):
        ContextConditionedLearner.from_algorithm_state(cfg, bad_gram_state)

    bad_pending_payload = ckpt.payload.model_copy(
        update={"pending_encodings": (("k", fingerprint({"snap": 1}), (1.0,)),)}
    )
    bad_pending_state = AlgorithmState[ContextLearnerStatePayload](
        schema_version=1, binding=ckpt.binding, payload=bad_pending_payload
    )
    with pytest.raises(ValueError, match="pending_encodings dimensions"):
        ContextConditionedLearner.from_algorithm_state(cfg, bad_pending_state)

    cfg_bandit = _make_config(feedback_mode="selected_action_bandit", minimum_evidence_steps=1)
    cutoff = _ts(0)
    snap = ContextSnapshot(
        schema_version=1,
        snapshot_id=Reference(id="b-unavail", version="1"),
        decision_cutoff=cutoff,
        features=(
            ContextFeatureValue(
                feature=FEAT_QUEUE,
                unit_semantics=QUEUE_UNIT,
                status="observed",
                value=1.0,
                source_available_at=cutoff,
                received_at=cutoff,
            ),
        ),
    )
    unavail_step = ContextDecisionStep(
        schema_version=1,
        step_id=Reference(id="b-st-unavail", version="1"),
        decision_cutoff=cutoff,
        feedback_available_at=cutoff,
        context=snap,
        feedback_mode="selected_action_bandit",
        executed_action=ACT_DEEP,
        logged_propensity=0.5,
        feedback=(
            ActionFeedbackEntry(action=ACT_FAST, status="unobserved", loss=None),
            ActionFeedbackEntry(action=ACT_DEEP, status="unavailable", loss=None),
        ),
    )
    rep_unavail = evaluate_context_prequential(cfg_bandit, [unavail_step])
    assert rep_unavail.arms[0].mean_selected_loss is None
    assert rep_unavail.arms[1].mean_selected_loss is None
    assert rep_unavail.comparable_outcome_steps == 0
    assert rep_unavail.delta_vs_unconditional_loss is None
    assert rep_unavail.evidence_disposition == "insufficient_evidence"


def test_codex_regressions_delayed_encoding_equals_key_missing_outcomes_and_hedge_mixture() -> None:
    """Regressions for all four Codex P2 findings on PR #439."""
    # 1. Delayed feedback preserves decision-time encoding across intermediate scaler updates and checkpoints
    cfg_std = _make_config(scaling_mode="causal_online_standardize", regularization=1.0)
    learner = ContextConditionedLearner(cfg_std)
    learner.observe(_full_info_step(0, queue_val=0.0, fast_loss=0.2, deep_loss=0.8))
    learner.observe(_full_info_step(1, queue_val=1.0, fast_loss=0.4, deep_loss=0.6))
    pending_step = _full_info_step(2, queue_val=2.0, fast_loss=0.1, deep_loss=0.9, delay_minutes=30)
    learner.predict(pending_step.context, pending_step.step_id)
    # Persist and restore across intermediate outlier observation (queue_val=100.0)
    ckpt = learner.to_algorithm_state(Reference(id="own-delay", version="1"))
    restored = ContextConditionedLearner.from_algorithm_state(
        cfg_std, AlgorithmState[ContextLearnerStatePayload].from_json(ckpt.to_json())
    )
    restored.observe(_full_info_step(3, queue_val=100.0, fast_loss=0.5, deep_loss=0.5))
    before_rhs = next(s for s in restored.to_payload().action_states if s.action == ACT_FAST).rhs_vector[1]
    restored.observe(pending_step)
    after_rhs = next(s for s in restored.to_payload().action_states if s.action == ACT_FAST).rhs_vector[1]
    # Decision-time z for x=2 with prior {0, 1} (mean=0.5, std=sqrt(0.5)) is +1.5/sqrt(0.5) = +2.1213203...
    expected_delta = 0.1 * (1.5 / math.sqrt(0.5))
    assert math.isclose(after_rhs - before_rhs, expected_delta, rel_tol=0.0, abs_tol=1e-12)

    # 2. Step ID containing '=' preserves idempotency across checkpoint round-trip
    eq_step = ContextDecisionStep(
        schema_version=1,
        step_id=Reference(id="step=0", version="v=1"),
        decision_cutoff=_ts(0),
        feedback_available_at=_ts(0),
        context=_full_info_step(0, queue_val=1.0).context,
        feedback_mode="full_information",
        feedback=(
            ActionFeedbackEntry(action=ACT_FAST, status="observed", loss=0.2),
            ActionFeedbackEntry(action=ACT_DEEP, status="observed", loss=0.8),
        ),
    )
    eq_learner = ContextConditionedLearner(_make_config())
    assert eq_learner.observe(eq_step) is True
    assert eq_learner.observe(eq_step) is False
    eq_ckpt = eq_learner.to_algorithm_state(Reference(id="own-eq", version="1"))
    eq_resumed = ContextConditionedLearner.from_algorithm_state(
        _make_config(), AlgorithmState[ContextLearnerStatePayload].from_json(eq_ckpt.to_json())
    )
    assert eq_resumed.observe(eq_step) is False
    assert eq_resumed.to_payload().action_states[0].observation_count == 1

    # 3. Ten completely unavailable full-information steps report None metrics and insufficient_evidence
    unavail_steps = [
        ContextDecisionStep(
            schema_version=1,
            step_id=Reference(id=f"u-{i}", version="1"),
            decision_cutoff=_ts(i * 10),
            feedback_available_at=_ts(i * 10),
            context=_full_info_step(i, queue_val=float(i)).context,
            feedback_mode="full_information",
            feedback=(
                ActionFeedbackEntry(action=ACT_FAST, status="unavailable", loss=None),
                ActionFeedbackEntry(action=ACT_DEEP, status="unavailable", loss=None),
            ),
        )
        for i in range(10)
    ]
    rep_all_unavail = evaluate_context_prequential(_make_config(minimum_evidence_steps=10), unavail_steps)
    assert rep_all_unavail.comparable_outcome_steps == 0
    assert rep_all_unavail.delta_vs_unconditional_loss is None
    assert rep_all_unavail.evidence_disposition == "insufficient_evidence"
    for arm in rep_all_unavail.arms:
        assert arm.observed_outcome_steps == 0
        assert arm.mean_selected_loss is None
        assert arm.mean_predictive_mse is None

    # 4. Single full-information step with losses (0.0, 1.0) evaluates uniform Hedge mixture loss = 0.5
    one_step = _full_info_step(0, queue_val=1.0, fast_loss=0.0, deep_loss=1.0)
    rep_hedge = evaluate_context_prequential(_make_config(minimum_evidence_steps=1), [one_step])
    hedge_arm = next(arm for arm in rep_hedge.arms if arm.arm_id == "context_free_hedge")
    assert hedge_arm.mean_selected_loss is not None
    assert math.isclose(hedge_arm.mean_selected_loss, 0.5, rel_tol=0.0, abs_tol=1e-12)


def test_codex_round2_snapshot_binding_arrival_order_and_duplicate_step_rejection() -> None:
    """Regressions for Codex P1/P2 findings: snapshot binding, arrival-order flush, duplicate step rejection."""
    # 1. P1: observe() rejects mismatched ContextSnapshot vs predicted snapshot (including across checkpoint)
    cfg_raw = _make_config(scaling_mode="raw", regularization=1.0)
    learner = ContextConditionedLearner(cfg_raw)
    step_pred = _full_info_step(0, queue_val=100.0, fast_loss=0.2, deep_loss=0.8)
    learner.predict(step_pred.context, step_pred.step_id)
    ckpt = learner.to_algorithm_state(Reference(id="own-snap", version="1"))
    resumed = ContextConditionedLearner.from_algorithm_state(
        cfg_raw, AlgorithmState[ContextLearnerStatePayload].from_json(ckpt.to_json())
    )
    step_tampered = _full_info_step(0, queue_val=1.0, fast_loss=0.2, deep_loss=0.8)
    with pytest.raises(ValueError, match="does not match predicted decision snapshot"):
        resumed.observe(step_tampered)
    # State must remain untouched after rejection
    assert resumed.to_payload().action_states[0].observation_count == 0

    # 2. P2: out-of-order delayed feedback flushes in feedback_available_at order under forgetting_factor < 1
    cfg_forget = _make_config(forgetting_factor=0.5, minimum_evidence_steps=1)
    # Step 0 at min 0: loss=0.0, available at min 30 (delay=30)
    # Step 1 at min 10: loss=1.0, available at min 20 (delay=10) -> arrives FIRST!
    # Step 2 at min 40: sees arrival order [step 1 (loss=1.0, weight 0.5), step 0 (loss=0.0, weight 1.0)]
    # Weighted unconditional mean = (0.5 * 1.0 + 1.0 * 0.0) / (0.5 + 1.0) = 1/3
    s0 = _full_info_step(0, queue_val=0.0, fast_loss=0.0, deep_loss=1.0, delay_minutes=30)
    s1 = _full_info_step(1, queue_val=0.0, fast_loss=1.0, deep_loss=0.0, delay_minutes=10)
    s2 = _full_info_step(4, queue_val=0.0, fast_loss=0.5, deep_loss=0.5, delay_minutes=0)
    rep_arr = evaluate_context_prequential(cfg_forget, [s0, s1, s2])
    # Verify exact unconditional mean at step 2 by checking MSE against (1/3, 2/3) on step 2
    # Step 0 pred=(0.5,0.5) err^2=0.5; Step 1 pred=(0.5,0.5) err^2=0.5;
    # Step 2 pred=(1/3,2/3) vs (0.5,0.5) -> err^2 = (1/6)^2 + (1/6)^2 = 1/18
    # Total MSE across 6 entries = (0.5 + 0.5 + 1/18) / 6 = 19 / 108
    uncond_arm = next(arm for arm in rep_arr.arms if arm.arm_id == "context_free_unconditional")
    assert uncond_arm.mean_predictive_mse is not None
    assert math.isclose(uncond_arm.mean_predictive_mse, 19.0 / 108.0, rel_tol=0.0, abs_tol=1e-12)

    # 3. P1: evaluate_context_prequential rejects repeated step IDs (prevents self-leakage & fake evidence)
    dup_step = _full_info_step(0, queue_val=1.0, fast_loss=0.2, deep_loss=0.8)
    cfg_dup = _make_config(minimum_evidence_steps=2)
    with pytest.raises(ValueError, match="Duplicate step_id"):
        evaluate_context_prequential(cfg_dup, [dup_step, dup_step])

    # 4. P2: evaluate_context_prequential validates feedback_mode up front even for a single un-flushed step
    cfg_bandit = _make_config(feedback_mode="selected_action_bandit", minimum_evidence_steps=1)
    with pytest.raises(ValueError, match="does not match hypothesis"):
        evaluate_context_prequential(cfg_bandit, [dup_step])

    # 5. P2: repeated predict() for a pending step preserves its original decision-time encoding
    cfg_std = _make_config(scaling_mode="causal_online_standardize", regularization=1.0)
    retry_learner = ContextConditionedLearner(cfg_std)
    retry_learner.observe(_full_info_step(0, queue_val=0.0, fast_loss=0.2, deep_loss=0.8))
    retry_learner.observe(_full_info_step(1, queue_val=1.0, fast_loss=0.4, deep_loss=0.6))
    pending = _full_info_step(2, queue_val=2.0, fast_loss=0.1, deep_loss=0.9, delay_minutes=30)
    retry_learner.predict(pending.context, pending.step_id)
    # Observe outlier at same cutoff (delay=0 at step 2 cutoff) and retry predict() for pending step
    outlier = ContextDecisionStep(
        schema_version=1,
        step_id=Reference(id="step-outlier-same-cutoff", version="1"),
        decision_cutoff=pending.decision_cutoff,
        feedback_available_at=pending.decision_cutoff,
        context=_full_info_step(2, queue_val=100.0).context,
        feedback_mode="full_information",
        feedback=(
            ActionFeedbackEntry(action=ACT_FAST, status="observed", loss=0.5),
            ActionFeedbackEntry(action=ACT_DEEP, status="observed", loss=0.5),
        ),
    )
    retry_learner.observe(outlier)
    retry_learner.predict(pending.context, pending.step_id)
    before_fast = next(s for s in retry_learner.to_payload().action_states if s.action == ACT_FAST).rhs_vector[1]
    retry_learner.observe(pending)
    after_fast = next(s for s in retry_learner.to_payload().action_states if s.action == ACT_FAST).rhs_vector[1]
    assert math.isclose(after_fast - before_fast, 0.1 * (1.5 / math.sqrt(0.5)), rel_tol=0.0, abs_tol=1e-12)


def test_codex_round3_nonzero_history_reduction_flag_and_hedge_flops() -> None:
    """Regressions for Codex P2 findings: fitted-history reduction check and Hedge FLOPs accounting."""
    # 1. Nonzero training history (x=1, y=0) and (x=2, y=1): query x=0 does NOT equal unconditional mean 0.5
    cfg_raw = _make_config(scaling_mode="raw", regularization=1.0)
    learner = ContextConditionedLearner(cfg_raw)
    learner.observe(_full_info_step(0, queue_val=1.0, fast_loss=0.0, deep_loss=1.0))
    learner.observe(_full_info_step(1, queue_val=2.0, fast_loss=1.0, deep_loss=0.0))
    snap_zero = ContextSnapshot(
        schema_version=1,
        snapshot_id=Reference(id="q-zero-hist", version="1"),
        decision_cutoff=_ts(20),
        features=(
            ContextFeatureValue(
                feature=FEAT_QUEUE,
                unit_semantics=QUEUE_UNIT,
                status="observed",
                value=0.0,
                source_available_at=_ts(19),
                received_at=_ts(20),
            ),
        ),
    )
    dec = learner.predict(snap_zero, Reference(id="s-zero-hist", version="1"))
    assert dec.reduced_to_context_free is False

    # 2. Hedge baseline FLOPs includes actual flushed update work (immediate > all-pending)
    immediate_steps = [_full_info_step(i, queue_val=0.0, delay_minutes=0) for i in range(6)]
    pending_steps = [_full_info_step(i, queue_val=0.0, delay_minutes=1000) for i in range(6)]
    rep_imm = evaluate_context_prequential(_make_config(minimum_evidence_steps=1), immediate_steps)
    rep_pend = evaluate_context_prequential(_make_config(minimum_evidence_steps=1), pending_steps)
    hedge_imm = next(arm for arm in rep_imm.arms if arm.arm_id == "context_free_hedge")
    hedge_pend = next(arm for arm in rep_pend.arms if arm.arm_id == "context_free_hedge")
    assert hedge_imm.cumulative_operational_cost_flops > hedge_pend.cumulative_operational_cost_flops


def test_observe_atomic_on_welford_overflow() -> None:
    """Numerical overflow in Welford m2 leaves action states, scalers, and pending cache untouched."""
    cfg_std = _make_config(scaling_mode="causal_online_standardize", regularization=1.0)
    learner = ContextConditionedLearner(cfg_std)
    step0 = _full_info_step(0, queue_val=1e154, fast_loss=0.2, deep_loss=0.8)
    step1 = _full_info_step(1, queue_val=-1e154, fast_loss=0.4, deep_loss=0.6)
    learner.predict(step0.context, step0.step_id)
    learner.observe(step0)
    learner.predict(step1.context, step1.step_id)
    before_json = learner.to_payload().to_json()
    with pytest.raises(ValidationError):
        learner.observe(step1)
    assert learner.to_payload().to_json() == before_json
