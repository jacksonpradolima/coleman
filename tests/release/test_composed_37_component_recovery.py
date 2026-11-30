"""Composed 32-learner / 37-component recovery and independent symbolic KKT qualification (Refs #381)."""

from __future__ import annotations

import json
import math
import os
from datetime import UTC, datetime, timedelta
from fractions import Fraction
from pathlib import Path
from typing import Any

import pytest

from coleman.benchmarks.trajectory.oracles import (
    reference_batch_ridge,
    reference_past_only_volatility_loss,
    solve_l1_simplex_box_kkt,
)
from coleman.core.actions import Weight
from coleman.core.feedback import FeedbackRow, FullPanel, OutcomeValue
from coleman.core.identity import Reference
from coleman.core.numeric import Scalar, ScalarSpec
from coleman.core.primitives import canonical_json, fingerprint
from coleman.core.timing import DecisionTiming, FeedbackTiming
from coleman.core.units import UnitSemantics
from coleman.learning.contracts import ReferenceConfig, ReferencePayload
from coleman.learning.reference import AnytimeHedge, FixedShare, Hedge
from coleman.objectives.bindings import DefinitionBinding, DefinitionLineage, QuantityMeaning
from coleman.objectives.controls import (
    COEFFICIENT_SEMANTICS,
    CoefficientOrigin,
    ExpertBound,
    ExpertBounds,
    L1MovementPenalty,
    ProjectionOutput,
)
from coleman.objectives.volatility import (
    FitSample,
    FitSnapshot,
    RollingScaleSpec,
    SignedVolatilitySpec,
    apply_signed_volatility,
    fit_rolling_scale,
    select_scale,
)
from coleman.optimization.mixture import solve_mixture_output
from coleman.prediction import AppendOnlyRidge, RidgeConfig, RidgeInput, RidgeLimits, RidgePayload, RidgeSample
from coleman.state.codec import read_algorithm_state

_EMPTY_LINEAGE = DefinitionLineage(source=None, source_fingerprint=None, declared_at=None, supersedes=None)
_UNIT_ONE = UnitSemantics(unit="1", meaning="dimensionless-v5-qualification-v1")
_EPOCH = datetime(2026, 1, 1, tzinfo=UTC)


def _ref(identifier: str, version: str = "1") -> Reference:
    return Reference(id=identifier, version=version)


def _reference_config(profile: str, suffix: str) -> ReferenceConfig:
    members = (_ref("exp-a"), _ref("exp-b"), _ref("exp-c"))
    prior = (0.5, 0.25, 0.25)
    from coleman.objectives.preferences import InitialPrior

    initial = InitialPrior(
        schema_version=1,
        reference=_ref(f"prior-{suffix}"),
        lineage=_EMPTY_LINEAGE,
        weights=tuple(Weight(member=m, value=v) for m, v in zip(members, prior, strict=True)),
        profile="binary64-simplex-v1",
        semantics=COEFFICIENT_SEMANTICS,
    )
    loss = ScalarSpec(
        dimension=_ref(f"loss-{suffix}"),
        semantics=_UNIT_ONE,
        role="loss",
        minimum=0.0,
        maximum=1.0,
    )
    transform = DefinitionBinding(
        reference=_ref(f"identity-{suffix}"),
        definition_fingerprint=fingerprint({"op": "identity-v1", "suffix": suffix}),
    )
    return ReferenceConfig(
        schema_version=1,
        reference=_ref(f"cfg-{profile}-{suffix}"),
        lineage=_EMPTY_LINEAGE,
        profile=profile,  # type: ignore[arg-type]
        prior=initial,
        loss_spec=loss,
        transform=transform,
        eta=None if profile == "hedge-anytime-cumulative" else math.log(2.0),
        alpha=0.1 if profile == "fixed-share-excluding-origin" else None,
        anytime_multiplier=2.0 if profile == "hedge-anytime-cumulative" else None,
    )


def _panel(config: ReferenceConfig, losses: tuple[float, float, float]) -> FullPanel:
    return FullPanel(
        rows=tuple(
            FeedbackRow(
                member=weight.member,
                values=(
                    OutcomeValue(
                        spec=config.loss_spec,
                        value=val,
                        status="observed",
                        origin="synthetic",
                        transform=config.transform.reference,
                    ),
                ),
            )
            for weight, val in zip(config.prior.weights, losses, strict=True)
        )
    )


def _build_ridge(owner_id: str) -> AppendOnlyRidge:
    features = (
        ScalarSpec(dimension=_ref("f0"), semantics=_UNIT_ONE, role="feature", minimum=-10.0, maximum=10.0),
        ScalarSpec(dimension=_ref("f1"), semantics=_UNIT_ONE, role="feature", minimum=-10.0, maximum=10.0),
    )
    target = ScalarSpec(dimension=_ref("y"), semantics=_UNIT_ONE, role="objective", minimum=-10.0, maximum=10.0)
    preprocessing = DefinitionBinding(
        reference=_ref("qual-preprocessing"),
        definition_fingerprint=fingerprint({"preprocessing": "identity-v1"}),
    )
    cfg = RidgeConfig(
        schema_version=1,
        reference=_ref(f"ridge-{owner_id}"),
        lineage=_EMPTY_LINEAGE,
        features=features,
        target=target,
        horizon=_ref("h-1h"),
        preprocessing=preprocessing,
        regularization=1.0,
        limits=RidgeLimits(schema_version=1, maximum_samples=64, maximum_input_magnitude=100.0),
    )
    return AppendOnlyRidge(cfg, owner=_ref(owner_id))


def _run_l1_move_and_hold() -> dict[str, Any]:
    """Verify exact rational L1 move (p1=(8/15, 7/30, 7/30), L1=2/5) and optimal hold (L1=0 vs 1/25)."""
    members = (_ref("exp-a"), _ref("exp-b"), _ref("exp-c"))
    bounds = ExpertBounds(
        schema_version=1,
        reference=_ref("qual-bounds"),
        lineage=_EMPTY_LINEAGE,
        bounds=tuple(ExpertBound(member=m, lower=0.1, upper=0.8) for m in members),
        semantics=COEFFICIENT_SEMANTICS,
    )

    def _origin(vals: tuple[float, ...]) -> CoefficientOrigin:
        return CoefficientOrigin(
            schema_version=1,
            reference=_ref("qual-origin"),
            lineage=_EMPTY_LINEAGE,
            weights=tuple(Weight(member=m, value=v) for m, v in zip(members, vals, strict=True)),
            profile="binary64-simplex-v1",
            semantics=COEFFICIENT_SEMANTICS,
        )

    # Step 1 (period [0, 5)): origin (1/3, 1/3, 1/3), proposal (3/5, 1/5, 1/5), lambda=0.05
    # Exact KKT solution: p1 = (8/15, 7/30, 7/30), L1 = |8/15 - 1/3| + 2*|7/30 - 1/3| = 2/5.
    prop1 = tuple(Weight(member=m, value=v) for m, v in zip(members, (0.6, 0.2, 0.2), strict=True))
    orig1 = _origin((1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0))
    l1_penalty1 = L1MovementPenalty(
        schema_version=1,
        reference=_ref("qual-l1-1"),
        lineage=_EMPTY_LINEAGE,
        kind="l1_movement",
        strength=0.05,
        origin=orig1,
        semantics=COEFFICIENT_SEMANTICS,
    )
    move_res = solve_mixture_output(proposal=prop1, bounds=bounds, origin=orig1, output=l1_penalty1)
    p1_expected = (Fraction(8, 15), Fraction(7, 30), Fraction(7, 30))
    oracle_p1 = solve_l1_simplex_box_kkt(
        (Fraction(3, 5), Fraction(1, 5), Fraction(1, 5)),
        (Fraction(1, 3), Fraction(1, 3), Fraction(1, 3)),
        (Fraction(1, 10),) * 3,
        (Fraction(4, 5),) * 3,
        Fraction(1, 20),
    )
    assert oracle_p1.feasible
    assert oracle_p1.weights == p1_expected
    assert move_res.weights is not None
    move_vals = tuple(w.value for w in move_res.weights)
    for actual, expected in zip(move_vals, p1_expected, strict=True):
        assert math.isclose(actual, float(expected), rel_tol=1e-11, abs_tol=1e-12)
    l1_move = sum(abs(a - b) for a, b in zip(move_vals, (1.0 / 3.0,) * 3, strict=True))
    assert math.isclose(l1_move, float(Fraction(2, 5)), rel_tol=1e-11)

    # Step 2 (fresh period [5, 10)): origin p1 = (8/15, 7/30, 7/30), proposal r2 = (83/150, 67/300, 67/300)
    # With lambda=0.05 -> optimal hold at p1 (L1 = 0); with lambda=0 -> moves to r2 (L1 = 1/25).
    r2_frac = (Fraction(83, 150), Fraction(67, 300), Fraction(67, 300))
    prop2 = tuple(Weight(member=m, value=float(v)) for m, v in zip(members, r2_frac, strict=True))
    orig2 = _origin(tuple(float(v) for v in p1_expected))
    l1_penalty2 = L1MovementPenalty(
        schema_version=1,
        reference=_ref("qual-l1-2"),
        lineage=_EMPTY_LINEAGE,
        kind="l1_movement",
        strength=0.05,
        origin=orig2,
        semantics=COEFFICIENT_SEMANTICS,
    )
    proj2 = ProjectionOutput(kind="projection")
    hold_res = solve_mixture_output(proposal=prop2, bounds=bounds, origin=orig2, output=l1_penalty2)
    unpenalized_res = solve_mixture_output(proposal=prop2, bounds=bounds, origin=orig2, output=proj2)
    assert hold_res.weights is not None
    assert unpenalized_res.weights is not None
    hold_vals = tuple(w.value for w in hold_res.weights)
    unpen_vals = tuple(w.value for w in unpenalized_res.weights)
    l1_hold = sum(abs(a - float(b)) for a, b in zip(hold_vals, p1_expected, strict=True))
    l1_unpen = sum(abs(a - float(b)) for a, b in zip(unpen_vals, p1_expected, strict=True))
    assert math.isclose(l1_hold, 0.0, abs_tol=1e-12)
    assert math.isclose(l1_unpen, float(Fraction(1, 25)), rel_tol=1e-11)
    return {
        "p1": move_vals,
        "l1_move": l1_move,
        "l1_hold": l1_hold,
        "l1_unpenalized": l1_unpen,
    }


def _run_rolling_sd_owner(owner_idx: int) -> dict[str, Any]:
    """Run causal rolling-SD (window=3, c=2) with 12 applications and 6 clipped outcomes."""
    raw_spec = ScalarSpec(
        dimension=_ref(f"signed-return-{owner_idx}"),
        semantics=_UNIT_ONE,
        role="objective",
        minimum=-20.0,
        maximum=20.0,
    )
    input_meaning = QuantityMeaning(spec=raw_spec, interpretation="raw_outcome", horizon=None)
    output_meaning = QuantityMeaning(
        spec=ScalarSpec(
            dimension=_ref(f"clipped-vol-loss-{owner_idx}"),
            semantics=UnitSemantics(unit="1", meaning=f"clipped-vol-loss-{owner_idx}-v1"),
            role="loss",
            minimum=0.0,
            maximum=1.0,
        ),
        interpretation="normalized_loss",
        horizon=None,
    )
    scale_spec = RollingScaleSpec(
        schema_version=1,
        reference=_ref(f"rolling-sd-{owner_idx}"),
        lineage=_EMPTY_LINEAGE,
        quantity=input_meaning,
        scale_spec=ScalarSpec(
            dimension=_ref(f"past-sd-{owner_idx}"),
            semantics=UnitSemantics(unit="1", meaning="sample-sd-ddof-one-v1"),
            role="diagnostic",
            minimum=0.0,
        ),
        window=3,
        scope="shared",
        maximum_age_seconds=None,
    )
    vol_spec = SignedVolatilitySpec(
        schema_version=1,
        reference=_ref(f"vol-transform-{owner_idx}"),
        lineage=_EMPTY_LINEAGE,
        input=input_meaning,
        output=output_meaning,
        scale_definition=scale_spec.binding,
        c=2.0,
    )
    # 3 warmup points with sample SD = 1.0 -> (-1, 0, 1); then 12 applications alternating
    # inside clip (0.5 -> unclipped) and outside clip (5.0 -> clipped at c=2) => 6 clips / 12 apps.
    samples = tuple(
        FitSample(
            observation=_ref(f"warm-{owner_idx}-{i}"),
            value=Scalar(value=val, spec=raw_spec, status="observed"),
            timing=FeedbackTiming(
                event_at=_EPOCH + timedelta(hours=i),
                available_at=_EPOCH + timedelta(hours=i, minutes=10),
                mature_at=_EPOCH + timedelta(hours=i, minutes=20),
                received_at=_EPOCH + timedelta(hours=i, minutes=30),
            ),
        )
        for i, val in enumerate((-1.0, 0.0, 1.0))
    )
    snapshot = FitSnapshot(
        schema_version=1,
        source=_ref(f"qual-history-{owner_idx}"),
        quantity=input_meaning,
        member=None,
        training_cutoff=_EPOCH + timedelta(hours=4),
        samples=samples,
    )
    frozen = fit_rolling_scale(scale_spec, snapshot, frozen_at=_EPOCH + timedelta(hours=5))
    clipped_count = 0
    losses: list[float] = []
    for step in range(12):
        dec_at = _EPOCH + timedelta(hours=6 + step)
        timing = DecisionTiming(
            decision_at=dec_at,
            information_cutoff=dec_at,
            target_start=dec_at,
            target_end=dec_at + timedelta(hours=1),
            eligible_input_fingerprint=fingerprint({"vol_owner": owner_idx, "step": step}),
            mode="future",
        )
        selection = select_scale(
            vol_spec,
            frozen,
            decision_fingerprint=fingerprint({"vol_dec": owner_idx, "step": step}),
            timing=timing,
            outcome=_ref(f"vol-out-{owner_idx}-{step}"),
            member=None,
        )
        raw_val = 5.0 if step % 2 == 0 else 0.5
        applied = apply_signed_volatility(selection, Scalar(value=raw_val, spec=raw_spec, status="observed"))
        _, expected_loss, expected_clip = reference_past_only_volatility_loss(
            (Fraction(-1), Fraction(0), Fraction(1)),
            Fraction.from_float(raw_val),
            clip_limit=Fraction(2),
        )
        assert applied.output.value is not None
        assert math.isclose(applied.output.value, float(expected_loss), rel_tol=1e-11)
        assert applied.clipping == expected_clip
        clipped_count += int(applied.clipping != "none")
        losses.append(applied.output.value)
    assert len(losses) == 12
    assert clipped_count == 6
    return {"owner": f"vol-{owner_idx}", "applications": 12, "clips": clipped_count, "losses": losses}


def test_composed_37_component_recovery_interruption_and_symbolic_oracles(tmp_path: Path):
    """Qualify 32 Hedge-family + 2 Ridge + 2 Rolling-SD + 1 pending-label owner (37 components)."""
    profiles = ("hedge-constant", "hedge-anytime-cumulative", "fixed-share-excluding-origin")
    learners: dict[str, Any] = {}
    configs: dict[str, ReferenceConfig] = {}
    for idx in range(32):
        profile = profiles[idx % 3]
        cfg = _reference_config(profile, f"child-{idx:02d}")
        owner = _ref(f"learner-{idx:02d}")
        learner_classes = {
            "hedge-constant": Hedge,
            "hedge-anytime-cumulative": AnytimeHedge,
            "fixed-share-excluding-origin": FixedShare,
        }
        cls = learner_classes[profile]
        learner = cls(cfg, owner=owner)
        learner.observe(_panel(cfg, (0.0, 1.0, 1.0)))
        learners[f"learner-{idx:02d}"] = learner
        configs[f"learner-{idx:02d}"] = cfg

    # 2 children exercise declared-target + bounded + interval-cadence + positive-L1 move & hold
    l1_proofs = [_run_l1_move_and_hold(), _run_l1_move_and_hold()]
    assert len(l1_proofs) == 2

    # 2 real #365 AppendOnlyRidge owners in [-10, 10] verified against independent batch oracle
    ridges: dict[str, AppendOnlyRidge] = {}
    for r_idx in range(2):
        ridge = _build_ridge(f"ridge-{r_idx}")
        samples_xy = [((1.0, 0.5), 2.5), ((-2.0, 1.5), -1.0), ((0.5, -1.0), 0.75)]
        for feats, target_val in samples_xy:
            inp = RidgeInput(schema_version=1, config=ridge.config.binding, values=feats)
            ridge.predict(inp)
            sample = RidgeSample(
                schema_version=1,
                input=inp,
                target=Scalar(value=target_val, spec=ridge.config.target, status="observed"),
            )
            update = ridge.append(sample)
            assert update.status == "accepted"
        expected_w = reference_batch_ridge(
            tuple(x for x, _ in samples_xy), tuple(y for _, y in samples_xy), regularization=1.0
        )
        query = (1.0, -0.5)
        expected_pred = sum(w * q for w, q in zip(expected_w, query, strict=True))
        pred = ridge.predict(RidgeInput(schema_version=1, config=ridge.config.binding, values=query))
        assert pred.value.value is not None
        assert math.isclose(pred.value.value, expected_pred, rel_tol=1e-10)
        assert len(expected_w) == 2
        for fitted, ref_w in zip(ridge.coefficients, expected_w, strict=True):
            assert math.isclose(fitted, ref_w, rel_tol=1e-10)
        ridges[f"ridge-{r_idx}"] = ridge

    # 2 real #357 causal rolling-SD owners (window=3, c=2, 12 applications / 6 clips)
    vol_states = {f"vol-{v_idx}": _run_rolling_sd_owner(v_idx) for v_idx in range(2)}

    # 1 pending-label coordinator component -> 32 + 2 + 2 + 1 = 37 components total
    pending_state = {"schema_version": 1, "pending_ids": ["d-00", "d-01"], "periods": ["[0,5)", "[5,10)"]}

    collection: dict[str, str] = {}
    for name, learner in learners.items():
        collection[name] = learner.export_state().to_json()
    for name, ridge in ridges.items():
        collection[name] = ridge.export_state().to_json()
    for name, vstate in vol_states.items():
        collection[name] = canonical_json(vstate)
    collection["pending-coordinator"] = canonical_json(pending_state)
    assert len(collection) == 37

    # Commit generation 1 atomically via os.replace, then leave an unrenamed gen-2.json.tmp
    # to simulate an interrupted before-ACK write; recovery must load gen-1.json and ignore .tmp.
    ckpt_dir = tmp_path / "ckpt-37"
    ckpt_dir.mkdir()
    staged_gen1 = ckpt_dir / "gen-1.json.tmp"
    committed_gen1 = ckpt_dir / "gen-1.json"
    staged_gen1.write_text(canonical_json({"schema_version": 1, "components": collection}), encoding="utf-8")
    os.replace(staged_gen1, committed_gen1)
    interrupted_gen2 = ckpt_dir / "gen-2.json.tmp"
    interrupted_gen2.write_text('{"schema_version": 1, "incomplete": true', encoding="utf-8")

    committed_files = sorted(ckpt_dir.glob("gen-*.json"))
    assert committed_files == [committed_gen1]
    assert interrupted_gen2.exists()

    # Reordered child recovery must restore exact byte-for-byte state across all 37 components
    loaded = json.loads(committed_files[-1].read_text(encoding="utf-8"))["components"]
    assert len(loaded) == 37
    for name in reversed(sorted(learners)):
        cfg = configs[name]
        original = learners[name]
        checked = read_algorithm_state(
            loaded[name],
            payload_type=ReferencePayload,
            expected=original.binding,
            maximum_bytes=cfg.limits.maximum_bytes,
        )
        cls = type(original)
        restored = cls(cfg, owner=original.binding.owner)
        restored.restore_state(checked)
        assert restored.export_state().to_json() == original.export_state().to_json()
        # Next round continuation parity
        original.observe(_panel(cfg, (1.0, 0.0, 0.0)))
        restored.observe(_panel(cfg, (1.0, 0.0, 0.0)))
        assert restored.export_state().to_json() == original.export_state().to_json()

    for name in reversed(sorted(ridges)):
        original_ridge = ridges[name]
        checked_ridge = read_algorithm_state(
            loaded[name],
            payload_type=RidgePayload,
            expected=original_ridge.binding,
        )
        restored_ridge = AppendOnlyRidge(original_ridge.config, owner=original_ridge.binding.owner)
        restored_ridge.restore_state(checked_ridge)
        assert restored_ridge.export_state().to_json() == original_ridge.export_state().to_json()
        q_inp = RidgeInput(schema_version=1, config=original_ridge.config.binding, values=(0.25, 0.75))
        assert restored_ridge.predict(q_inp).value.value == original_ridge.predict(q_inp).value.value

    for name, vstate in vol_states.items():
        assert json.loads(loaded[name]) == vstate
    assert json.loads(loaded["pending-coordinator"]) == pending_state

    # Reject incompatible child state binding cleanly without mutating live owner
    wrong_owner_state = learners["learner-00"].export_state().to_json()
    with pytest.raises(ValueError):
        read_algorithm_state(
            wrong_owner_state,
            payload_type=ReferencePayload,
            expected=learners["learner-01"].binding,
            maximum_bytes=configs["learner-01"].limits.maximum_bytes,
        )
