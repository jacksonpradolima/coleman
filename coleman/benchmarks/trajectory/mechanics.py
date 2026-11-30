"""Independent mathematical mechanics checks for shipped v5 components.

Each check executes the real production component (never mocked) and compares
its output against an independent reference implementation in
``coleman.benchmarks.trajectory.oracles``.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from fractions import Fraction

from coleman.benchmarks.trajectory.contracts import MechanicsCheckOutcome
from coleman.benchmarks.trajectory.oracles import (
    reference_batch_ridge,
    reference_funded_book_step,
    reference_past_only_volatility_loss,
    sequential_prox_then_project,
    solve_l1_simplex_box_kkt,
)
from coleman.core.actions import Weight
from coleman.core.identity import Reference
from coleman.core.numeric import Scalar, ScalarSpec
from coleman.core.primitives import fingerprint
from coleman.core.timing import DecisionTiming, FeedbackTiming
from coleman.core.units import UnitSemantics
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
from coleman.prediction import AppendOnlyRidge, RidgeConfig, RidgeInput, RidgeLimits, RidgeSample
from coleman.problems.portfolio import AssetWeight, Book, Exact, Fees, Position, PricePanel, PriceQuote, Target, execute

_EMPTY_LINEAGE = DefinitionLineage(source=None, source_fingerprint=None, declared_at=None, supersedes=None)
_UNIT_ONE = UnitSemantics(unit="1", meaning="dimensionless-benchmark-v1")
_EPOCH = datetime(2026, 1, 1, tzinfo=UTC)


def _ref(name: str, version: str = "1") -> Reference:
    """Build a versioned public reference."""
    return Reference(id=name, version=version)


def _make_l1_inputs(
    proposal: tuple[float, ...],
    origin: tuple[float, ...],
    lower: tuple[float, ...],
    upper: tuple[float, ...],
    lam: float | None,
) -> tuple[tuple[Weight, ...], ExpertBounds, CoefficientOrigin, ProjectionOutput | L1MovementPenalty]:
    """Construct validated production mixture inputs for an L1/projection check."""
    members = tuple(_ref(f"exp-{i}") for i in range(len(proposal)))
    prop_weights = tuple(Weight(member=m, value=v) for m, v in zip(members, proposal, strict=True))
    orig_weights = tuple(Weight(member=m, value=v) for m, v in zip(members, origin, strict=True))
    bounds = ExpertBounds(
        schema_version=1,
        reference=_ref("bench-bounds"),
        lineage=_EMPTY_LINEAGE,
        bounds=tuple(
            ExpertBound(member=m, lower=lo, upper=hi) for m, lo, hi in zip(members, lower, upper, strict=True)
        ),
        semantics=COEFFICIENT_SEMANTICS,
    )
    coef_origin = CoefficientOrigin(
        schema_version=1,
        reference=_ref("bench-origin"),
        lineage=_EMPTY_LINEAGE,
        weights=orig_weights,
        profile="binary64-simplex-v1",
        semantics=COEFFICIENT_SEMANTICS,
    )
    output: ProjectionOutput | L1MovementPenalty
    if lam is None:
        output = ProjectionOutput(kind="projection")
    else:
        output = L1MovementPenalty(
            schema_version=1,
            reference=_ref("bench-l1"),
            lineage=_EMPTY_LINEAGE,
            kind="l1_movement",
            strength=lam,
            origin=coef_origin,
            semantics=COEFFICIENT_SEMANTICS,
        )
    return prop_weights, bounds, coef_origin, output


def _check_l1_rational_and_shortcut() -> MechanicsCheckOutcome:
    """Reproduce #368's rational L1 fixture and reject sequential prox-then-project."""
    proposal = (Fraction(3, 4), Fraction(1, 4), Fraction(0))
    origin = (Fraction(1, 4), Fraction(1, 4), Fraction(1, 2))
    lower = (Fraction(0), Fraction(0), Fraction(0))
    upper = (Fraction(1, 2), Fraction(1), Fraction(1))
    lam = Fraction(1, 8)
    oracle = solve_l1_simplex_box_kkt(proposal, origin, lower, upper, lam)
    shortcut = sequential_prox_then_project(proposal, origin, lower, upper, lam)
    prop_w, bounds, coef_origin, output = _make_l1_inputs(
        tuple(float(x) for x in proposal),
        tuple(float(x) for x in origin),
        tuple(float(x) for x in lower),
        tuple(float(x) for x in upper),
        float(lam),
    )
    result = solve_mixture_output(proposal=prop_w, bounds=bounds, origin=coef_origin, output=output)
    ok = (
        oracle.feasible
        and oracle.weights is not None
        and result.status == "optimal"
        and result.certificate is not None
        and result.certificate.exact_weights == oracle.weights
        and result.certificate.exact_objective == oracle.objective
        and shortcut != oracle.weights
    )
    return MechanicsCheckOutcome(
        check_id="l1-rational-kkt-and-shortcut-rejection",
        source_issue="#368",
        status="passed" if ok else "failed",
        tolerance="0",
        expected_summary=f"exact={oracle.weights};shortcut_differs={shortcut != oracle.weights}",
        observed_summary=(
            f"status={result.status};exact={result.certificate.exact_weights if result.certificate else None}"
        ),
        notes=(
            "Exact rational KKT active-face match; sequential prox-then-project produces a distinct suboptimal point."
        ),
    )


def _check_l1_zero_hold_and_infeasible() -> MechanicsCheckOutcome:
    """Check lambda=0 reduction, feasible whole-vector hold, nonunique dual and infeasibility."""
    proposal = (Fraction(3, 4), Fraction(1, 4))
    origin = (Fraction(1, 2), Fraction(1, 2))
    lower = (Fraction(0), Fraction(0))
    upper = (Fraction(1), Fraction(1))
    # 1) lambda=0 matches projection exactly
    p_w, bounds, coef_o, out_proj = _make_l1_inputs((0.75, 0.25), (0.5, 0.5), (0.0, 0.0), (1.0, 1.0), None)
    _, _, _, out_zero = _make_l1_inputs((0.75, 0.25), (0.5, 0.5), (0.0, 0.0), (1.0, 1.0), 0.0)
    res_proj = solve_mixture_output(proposal=p_w, bounds=bounds, origin=coef_o, output=out_proj)
    res_zero = solve_mixture_output(proposal=p_w, bounds=bounds, origin=coef_o, output=out_zero)
    # 2) Large lambda yields feasible whole-vector hold with nonunique dual interval
    lam_hold = Fraction(1, 2)
    oracle_hold = solve_l1_simplex_box_kkt(proposal, origin, lower, upper, lam_hold)
    _, _, _, out_hold = _make_l1_inputs((0.75, 0.25), (0.5, 0.5), (0.0, 0.0), (1.0, 1.0), 0.5)
    res_hold = solve_mixture_output(proposal=p_w, bounds=bounds, origin=coef_o, output=out_hold)
    # 3) Infeasible box intersection returns status='infeasible'
    oracle_inf = solve_l1_simplex_box_kkt(
        proposal, origin, (Fraction(3, 4), Fraction(1, 2)), (Fraction(1), Fraction(1)), Fraction(1, 8)
    )
    p_inf, b_inf, o_inf, out_inf = _make_l1_inputs((0.75, 0.25), (0.5, 0.5), (0.75, 0.5), (1.0, 1.0), 0.125)
    res_inf = solve_mixture_output(proposal=p_inf, bounds=b_inf, origin=o_inf, output=out_inf)

    nonunique_dual = (
        oracle_hold.dual_interval is not None and oracle_hold.dual_interval[0] < oracle_hold.dual_interval[1]
    )
    ok = (
        res_proj.certificate is not None
        and res_zero.certificate is not None
        and res_proj.certificate.exact_weights == res_zero.certificate.exact_weights
        and res_hold.certificate is not None
        and res_hold.certificate.exact_weights == origin
        and nonunique_dual
        and not oracle_inf.feasible
        and res_inf.status == "infeasible"
    )
    return MechanicsCheckOutcome(
        check_id="l1-zero-hold-nonunique-dual-infeasible",
        source_issue="#368",
        status="passed" if ok else "failed",
        tolerance="0",
        expected_summary=f"hold={origin};nonunique_dual={nonunique_dual};infeasible={not oracle_inf.feasible}",
        observed_summary=(
            f"zero_eq_proj={res_proj.weights == res_zero.weights};hold_status={res_hold.status};inf={res_inf.status}"
        ),
        notes=(
            "Verifies lambda=0 reduction, exact whole-vector hold, nonunique KKT dual interval and empty box rejection."
        ),
    )


def _check_past_only_volatility_and_clipping() -> MechanicsCheckOutcome:
    """Verify #357 past-only sample volatility, clipping saturation and future-append invariance."""
    signed_spec = ScalarSpec(
        dimension=_ref("signed-outcome"),
        role="objective",
        semantics=UnitSemantics(unit="1", meaning="signed-synthetic-outcome-v1"),
    )
    loss_spec = ScalarSpec(
        dimension=_ref("bounded-loss"),
        role="loss",
        semantics=UnitSemantics(unit="1", meaning="bounded-loss-v1"),
        minimum=0.0,
        maximum=1.0,
    )
    scale_spec = ScalarSpec(
        dimension=_ref("sample-sd"),
        role="diagnostic",
        semantics=UnitSemantics(unit="1", meaning="past-only-sample-sd-v1"),
        minimum=0.0,
    )
    quantity = QuantityMeaning(
        spec=signed_spec,
        interpretation="raw_outcome",
        horizon=_ref("one-day"),
    )
    roll_spec = RollingScaleSpec(
        schema_version=1,
        reference=_ref("bench-rolling-sd"),
        lineage=_EMPTY_LINEAGE,
        quantity=quantity,
        scale_spec=scale_spec,
        window=4,
        scope="shared",
        maximum_age_seconds=86400 * 10,
    )
    vol_spec = SignedVolatilitySpec(
        schema_version=1,
        reference=_ref("bench-vol-transform"),
        lineage=_EMPTY_LINEAGE,
        kind="signed_volatility",
        input=quantity,
        output=QuantityMeaning(
            spec=loss_spec,
            interpretation="normalized_loss",
            horizon=_ref("one-day"),
        ),
        scale_definition=roll_spec.binding,
        c=2.0,
    )
    past = (Fraction(1, 2), Fraction(-1, 2), Fraction(3, 2), Fraction(-3, 2))
    cutoff = _EPOCH + timedelta(days=4)
    samples = tuple(
        FitSample(
            observation=_ref(f"obs-{idx}"),
            value=Scalar(spec=signed_spec, value=float(val), status="observed"),
            timing=FeedbackTiming(
                event_at=_EPOCH + timedelta(days=idx),
                available_at=_EPOCH + timedelta(days=idx),
                mature_at=_EPOCH + timedelta(days=idx),
                received_at=_EPOCH + timedelta(days=idx),
            ),
        )
        for idx, val in enumerate(past)
    )
    snap = FitSnapshot(
        schema_version=1,
        source=_ref("bench-series"),
        quantity=quantity,
        member=None,
        training_cutoff=cutoff,
        samples=samples,
    )
    frozen_scale = fit_rolling_scale(roll_spec, snap, frozen_at=cutoff)
    decision_timing = DecisionTiming(
        decision_at=cutoff,
        information_cutoff=cutoff,
        target_start=cutoff,
        target_end=cutoff + timedelta(days=1),
        eligible_input_fingerprint=snap.fingerprint,
        mode="future",
    )
    selected = select_scale(
        vol_spec,
        frozen_scale,
        decision_fingerprint=fingerprint({"decision": "bench-vol-1"}),
        timing=decision_timing,
        outcome=_ref("obs-target"),
    )
    # Apply to a saturating positive outcome (z > c=2.0 -> upper clip -> loss = 0.0)
    high_val = Fraction(10)
    app_high = apply_signed_volatility(
        selected,
        Scalar(spec=signed_spec, value=float(high_val), status="observed"),
    )
    _, oracle_loss_high, oracle_clip_high = reference_past_only_volatility_loss(past, high_val, clip_limit=Fraction(2))
    # Verify future-normalization leakage rejection: sample after cutoff must raise ValueError
    leaked_rejected = False
    try:
        FitSnapshot(
            schema_version=1,
            source=_ref("bench-series"),
            quantity=quantity,
            member=None,
            training_cutoff=cutoff,
            samples=(
                *samples,
                FitSample(
                    observation=_ref("obs-future"),
                    value=Scalar(spec=signed_spec, value=5.0, status="observed"),
                    timing=FeedbackTiming(
                        event_at=cutoff + timedelta(days=1),
                        available_at=cutoff + timedelta(days=1),
                        mature_at=cutoff + timedelta(days=1),
                        received_at=cutoff + timedelta(days=1),
                    ),
                ),
            ),
        )
    except ValueError:
        leaked_rejected = True

    ok = (
        frozen_scale.status == "available"
        and app_high.clipping == oracle_clip_high
        and app_high.output.value is not None
        and abs(app_high.output.value - float(oracle_loss_high)) <= 1e-12
        and leaked_rejected
    )
    return MechanicsCheckOutcome(
        check_id="volatility-past-only-clipping-and-leakage-guard",
        source_issue="#357",
        status="passed" if ok else "failed",
        tolerance="1e-12",
        expected_summary=f"clip={oracle_clip_high};loss={float(oracle_loss_high)};leak_rejected=True",
        observed_summary=f"clip={app_high.clipping};loss={app_high.output.value};leak_rejected={leaked_rejected}",
        notes="Verifies strictly past-only rolling sample SD, clipping saturation receipt and future-sample rejection.",
    )


def _check_online_ridge_vs_batch_oracle() -> MechanicsCheckOutcome:
    """Verify #365 AppendOnlyRidge matches independent batch Gaussian elimination."""
    cfg = RidgeConfig(
        schema_version=1,
        reference=_ref("bench-ridge"),
        lineage=_EMPTY_LINEAGE,
        features=tuple(
            ScalarSpec(dimension=_ref(name), role="feature", semantics=_UNIT_ONE) for name in ("f0", "f1", "f2")
        ),
        target=ScalarSpec(dimension=_ref("y"), role="objective", semantics=_UNIT_ONE),
        horizon=_ref("step-1"),
        preprocessing=DefinitionBinding(
            reference=_ref("identity-features"),
            definition_fingerprint=fingerprint({"op": "identity"}),
        ),
        regularization=1.5,
        limits=RidgeLimits(schema_version=1, maximum_samples=64),
    )
    model = AppendOnlyRidge(cfg, owner=_ref("bench-ridge-owner"))
    rows = (
        ((1.0, 0.5, -0.25), 0.75),
        ((1.0, -1.0, 0.5), -0.5),
        ((1.0, 2.0, 1.0), 2.25),
        ((1.0, -0.5, -1.5), -1.0),
    )
    for feats, target in rows:
        sample = RidgeSample(
            schema_version=1,
            input=RidgeInput(schema_version=1, config=cfg.binding, values=feats),
            target=Scalar(spec=cfg.target, value=target, status="observed"),
        )
        model.append(sample)
    oracle_beta = reference_batch_ridge(
        tuple(r[0] for r in rows),
        tuple(r[1] for r in rows),
        regularization=1.5,
    )
    probe = (1.0, 0.75, -0.5)
    pred = model.predict(RidgeInput(schema_version=1, config=cfg.binding, values=probe))
    oracle_pred = sum(x * b for x, b in zip(probe, oracle_beta, strict=True))
    max_coef_err = max(abs(a - b) for a, b in zip(model.coefficients, oracle_beta, strict=True))
    pred_val = pred.value.value if pred.value is not None else None
    pred_err = abs(pred_val - oracle_pred) if pred_val is not None else float("inf")
    ok = max_coef_err <= 1e-12 and pred_err <= 1e-12
    return MechanicsCheckOutcome(
        check_id="online-ridge-vs-independent-batch-fit",
        source_issue="#365",
        status="passed" if ok else "failed",
        tolerance="1e-12",
        expected_summary=f"oracle_pred={oracle_pred:.12f}",
        observed_summary=f"pred={pred_val};max_coef_err={max_coef_err:.2e}",
        notes="Independent closed-form Gaussian elimination matches AppendOnlyRidge on identical eligible prefixes.",
    )


def _check_funded_book_accounting_oracle() -> MechanicsCheckOutcome:
    """Verify #378 funded-book execution matches exact rational oracle with no L1 fee leakage."""
    assets = (_ref("asset-a"), _ref("asset-b"))
    book = Book(
        schema_version=1,
        reference=_ref("bench-book"),
        cash=Exact.of(Fraction(40)),
        positions=(
            Position(asset=assets[0], units=Exact.of(Fraction(30))),
            Position(asset=assets[1], units=Exact.of(Fraction(30))),
        ),
        sequence=0,
        charged_periods=(),
    )
    prices = PricePanel(
        schema_version=1,
        source=_ref("bench-prices"),
        source_fingerprint=fingerprint({"panel": "bench-step-1"}),
        at=_EPOCH,
        quotes=(
            PriceQuote(
                asset=assets[0], value=Exact.of(Fraction(2)), status="observed", event_at=_EPOCH, available_at=_EPOCH
            ),
            PriceQuote(
                asset=assets[1], value=Exact.of(Fraction(1)), status="observed", event_at=_EPOCH, available_at=_EPOCH
            ),
        ),
    )
    target = Target(
        schema_version=1,
        reference=_ref("bench-target"),
        weights=(
            AssetWeight(asset=assets[0], value=Exact.of(Fraction(3, 5))),
            AssetWeight(asset=assets[1], value=Exact.of(Fraction(2, 5))),
        ),
    )
    fees = Fees(
        schema_version=1,
        reference=_ref("bench-fees"),
        period=_ref("period-1"),
        declared_at=_EPOCH,
        proportional=Exact.of(Fraction(1, 100)),
        recurring=Exact.of(Fraction(1, 2)),
        status="observed",
    )
    execution = execute(book, prices, target, fees, request=_ref("rebalance-1"))
    oracle_cash, oracle_units, oracle_fee, oracle_net = reference_funded_book_step(
        cash=Fraction(40),
        units=(Fraction(30), Fraction(30)),
        prices=(Fraction(2), Fraction(1)),
        target_weights=(Fraction(3, 5), Fraction(2, 5)),
        fee_rate=Fraction(1, 100),
        recurring_fee=Fraction(1, 2),
    )
    total_paid = (
        execution.proportional_paid.fraction + execution.recurring_paid.fraction
        if execution.proportional_paid is not None and execution.recurring_paid is not None
        else None
    )
    ok = (
        execution.status == "executed"
        and execution.net_value is not None
        and total_paid is not None
        and execution.after.cash.fraction == oracle_cash
        and tuple(p.units.fraction for p in execution.after.positions) == oracle_units
        and total_paid == oracle_fee
        and execution.net_value.fraction == oracle_net
    )
    net_summary = execution.net_value.fraction if execution.net_value is not None else None
    return MechanicsCheckOutcome(
        check_id="funded-book-rebalance-vs-exact-rational-oracle",
        source_issue="#378",
        status="passed" if ok else "failed",
        tolerance="0",
        expected_summary=f"net={oracle_net};fee={oracle_fee}",
        observed_summary=f"status={execution.status};net={net_summary};fee={total_paid}",
        notes=(
            "Exact rational funded-book settlement matches independent "
            "piecewise-linear solver; no L1 objective fee charged."
        ),
    )


def run_independent_mechanics_checks() -> tuple[MechanicsCheckOutcome, ...]:
    """Execute all required independent mechanics checks against real shipped components.

    Returns
    -------
    tuple of MechanicsCheckOutcome
        Ordered verification results covering #368, #357, #365 and #378.
    """
    return (
        _check_l1_rational_and_shortcut(),
        _check_l1_zero_hold_and_infeasible(),
        _check_past_only_volatility_and_clipping(),
        _check_online_ridge_vs_batch_oracle(),
        _check_funded_book_accounting_oracle(),
    )
