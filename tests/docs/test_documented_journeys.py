"""Verify documented journey arithmetic, stateless solves and navigation consistency."""

from __future__ import annotations

import importlib.util
import math
import tomllib
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

from coleman.core.actions import Weight
from coleman.core.feedback import FeedbackRow, FullPanel, OutcomeValue
from coleman.core.identity import Reference
from coleman.core.numeric import ScalarSpec
from coleman.core.primitives import fingerprint
from coleman.core.quantities import Quantity
from coleman.core.units import UnitSemantics
from coleman.learning.contracts import ReferenceConfig, ReferenceProfile
from coleman.learning.reference import AnytimeHedge, FixedShare, Hedge
from coleman.objectives.bindings import DefinitionBinding, DefinitionLineage
from coleman.objectives.preferences import COEFFICIENT_SEMANTICS, InitialPrior
from coleman.selection import (
    CoverageCandidate,
    CoverageConstraints,
    CoverageOutcome,
    CoverageProblem,
    SearchLimits,
    solve_coverage,
)

ROOT = Path(__file__).parents[2]


def _ref(identifier: str) -> Reference:
    return Reference(id=identifier, version="1")


def _reference_config(profile: ReferenceProfile) -> ReferenceConfig:
    lineage = DefinitionLineage(source=None, source_fingerprint=None, declared_at=None, supersedes=None)
    members = (_ref("expert-a"), _ref("expert-b"), _ref("expert-c"))
    prior = InitialPrior(
        schema_version=1,
        reference=_ref("documented-positive-prior"),
        lineage=lineage,
        weights=tuple(
            Weight(member=member, value=value) for member, value in zip(members, (0.5, 0.25, 0.25), strict=True)
        ),
        profile="binary64-simplex-v1",
        semantics=COEFFICIENT_SEMANTICS,
    )
    loss = ScalarSpec(
        dimension=_ref("documented-ci-loss"),
        semantics=UnitSemantics(unit="1", meaning="documented-unit-loss-v1"),
        role="loss",
        minimum=0.0,
        maximum=1.0,
    )
    transform = DefinitionBinding(
        reference=_ref("documented-identity-transform"),
        definition_fingerprint=fingerprint({"operation": "documented-identity-transform-v1"}),
    )
    return ReferenceConfig(
        schema_version=1,
        reference=_ref(f"documented-{profile}"),
        lineage=lineage,
        profile=profile,
        prior=prior,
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
                        value=value,
                        status="observed",
                        origin="synthetic",
                        transform=config.transform.reference,
                    ),
                ),
            )
            for weight, value in zip(config.prior.weights, losses, strict=True)
        ),
    )


def test_documented_expert_mixture_arithmetic_matches_independent_rationals():
    """Verify exact documented weights for Hedge, AnytimeHedge and FixedShare."""
    # Constant Hedge: eta=ln(2), prior=(1/2, 1/4, 1/4)
    hedge_cfg = _reference_config("hedge-constant")
    hedge = Hedge(hedge_cfg, owner=_ref("doc-owner"))
    hedge.observe(_panel(hedge_cfg, (0.0, 1.0, 1.0)))
    assert all(
        math.isclose(actual.value, float(expected), rel_tol=1e-12)
        for actual, expected in zip(hedge.weights, (Fraction(2, 3), Fraction(1, 6), Fraction(1, 6)), strict=True)
    )
    hedge.observe(_panel(hedge_cfg, (1.0, 0.0, 0.0)))
    assert all(
        math.isclose(actual.value, float(expected), rel_tol=1e-12)
        for actual, expected in zip(hedge.weights, (Fraction(1, 2), Fraction(1, 4), Fraction(1, 4)), strict=True)
    )

    # AnytimeHedge: anytime_multiplier=2.0, eta_next = 2*sqrt(ln(3) / (updates + 1))
    anytime_cfg = _reference_config("hedge-anytime-cumulative")
    anytime = AnytimeHedge(anytime_cfg, owner=_ref("doc-owner"))
    anytime.observe(_panel(anytime_cfg, (0.0, 1.0, 1.0)))
    eta1 = 2.0 * math.sqrt(math.log(3.0) / 2.0)
    raw = (0.5, 0.25 * math.exp(-eta1), 0.25 * math.exp(-eta1))
    expected_anytime_1 = tuple(v / sum(raw) for v in raw)
    assert all(
        math.isclose(actual.value, expected, rel_tol=1e-12)
        for actual, expected in zip(anytime.weights, expected_anytime_1, strict=True)
    )
    anytime.observe(_panel(anytime_cfg, (1.0, 0.0, 0.0)))
    assert all(
        math.isclose(actual.value, expected, rel_tol=1e-12)
        for actual, expected in zip(anytime.weights, (0.5, 0.25, 0.25), strict=True)
    )

    # FixedShare: eta=ln(2), alpha=0.1 -> (37/60, 23/120, 23/120) then (178/415, 237/830, 237/830)
    fs_cfg = _reference_config("fixed-share-excluding-origin")
    fs = FixedShare(fs_cfg, owner=_ref("doc-owner"))
    fs.observe(_panel(fs_cfg, (0.0, 1.0, 1.0)))
    assert all(
        math.isclose(actual.value, float(expected), rel_tol=1e-12)
        for actual, expected in zip(fs.weights, (Fraction(37, 60), Fraction(23, 120), Fraction(23, 120)), strict=True)
    )
    fs.observe(_panel(fs_cfg, (1.0, 0.0, 0.0)))
    assert all(
        math.isclose(actual.value, float(expected), rel_tol=1e-12)
        for actual, expected in zip(
            fs.weights, (Fraction(178, 415), Fraction(237, 830), Fraction(237, 830)), strict=True
        )
    )


def test_documented_stateless_solver_example_matches_exact_result():
    """Verify the documented 3-suite finite coverage solve without any learner loop."""
    seconds = UnitSemantics(unit="s", meaning="modeled-serial-suite-duration-v1")
    credit = UnitSemantics(unit="1", meaning="synthetic-covered-fault-credit-v1")
    problem = CoverageProblem(
        schema_version=1,
        data_fingerprint=fingerprint({"fixture": "documented-three-suite-v1"}),
        objective_semantics=credit,
        candidates=tuple(
            CoverageCandidate(candidate_id=name, cost=Quantity(value=Decimal(cost), semantics=seconds), covers=covers)
            for name, cost, covers in (("A", "2", ("x", "y")), ("B", "2", ("y", "z")), ("C", "1", ("z",)))
        ),
        outcomes=tuple(
            CoverageOutcome(outcome_id=name, weight=Quantity(value=Decimal(weight), semantics=credit))
            for name, weight in (("x", "0.5"), ("y", "0.3"), ("z", "0.2"))
        ),
        constraints=CoverageConstraints(budget=Quantity(value=Decimal("3"), semantics=seconds)),
    )
    result = solve_coverage(problem, method="branch_bound_v1", limits=SearchLimits(deadline_seconds=None))
    assert result.status == "optimal"
    assert result.selected_ids == ("A", "C")
    assert result.cost is not None
    assert result.cost.value == Decimal("3")
    assert result.objective is not None
    assert result.objective.value == Decimal("1.0")


def test_documented_tcpci_example_executes_with_real_mapping():
    """Verify the public TCPCI example runs cleanly and retains deferred tests separately."""
    import sys

    spec = importlib.util.spec_from_file_location("doc_tcpci_example", ROOT / "examples" / "tcpci" / "ci.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
        result = module.run_example()
    finally:
        sys.modules.pop(spec.name, None)
    assert len(result.rounds) == 3
    for row in result.rounds:
        assert 0 < len(row.mapping.executed.action.selected) < len(row.mapping.problem.tests)


def test_zensical_nav_files_exist_and_include_redesigned_entry_pages():
    """Verify every nav entry in zensical.toml resolves to a real docs file."""
    config = tomllib.loads((ROOT / "zensical.toml").read_text(encoding="utf-8"))
    pages: list[str] = []

    def _walk(node: object) -> None:
        if isinstance(node, list):
            for item in node:
                _walk(item)
        elif isinstance(node, dict):
            for value in node.values():
                _walk(value)
        elif isinstance(node, str):
            pages.append(node)

    _walk(config["project"]["nav"])
    for rel in pages:
        assert (ROOT / "docs" / rel).is_file(), f"Missing nav target: docs/{rel}"
    for required in (
        "nutshell.md",
        "core-installation.md",
        "journeys.md",
        "use-case-gallery.md",
        "v5-compatibility.md",
    ):
        assert required in pages
