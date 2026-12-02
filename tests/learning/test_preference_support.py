"""Independent oracle, causal cutoff, impossible-aspiration and wheel tests for #367."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from coleman.core.identity import Reference
from coleman.core.numeric import Scalar, ScalarSpec
from coleman.core.primitives import fingerprint
from coleman.core.units import UnitSemantics
from coleman.learning.preference_support import (
    PreferenceLearnerOwner,
    compute_respondent_burden,
    evaluate_preference_protocol,
    select_reference_point_alternative,
)
from coleman.learning.preference_support_contracts import (
    DisplayedAlternative,
    HumanJudgment,
    JudgmentOutcome,
    ObjectiveAttributeSpec,
    PreferenceInferenceConfig,
    PreferenceStatePayload,
    ReferencePointSpec,
)
from coleman.objectives.bindings import DefinitionLineage
from coleman.state.codec import read_algorithm_state

_EMPTY_LINEAGE = DefinitionLineage(source=None, source_fingerprint=None, declared_at=None, supersedes=None)
_EPOCH = datetime(2026, 3, 1, tzinfo=UTC)
_TIME_UNIT = UnitSemantics(unit="s", meaning="execution-time-seconds-v1")
_DETECTION_UNIT = UnitSemantics(unit="1", meaning="failure-detection-ratio-v1")
_ALT_UNIT = UnitSemantics(unit="ms", meaning="latency-milliseconds-v1")


def _ref(identifier: str, version: str = "1") -> Reference:
    return Reference(id=identifier, version=version)


def _attr_specs() -> tuple[ObjectiveAttributeSpec, ObjectiveAttributeSpec]:
    return (
        ObjectiveAttributeSpec(
            spec=ScalarSpec(dimension=_ref("runtime"), semantics=_TIME_UNIT, role="objective", minimum=0.0),
            direction="minimize",
        ),
        ObjectiveAttributeSpec(
            spec=ScalarSpec(
                dimension=_ref("detection"), semantics=_DETECTION_UNIT, role="objective", minimum=0.0, maximum=1.0
            ),
            direction="maximize",
        ),
    )


def _alt(alt_id: str, runtime: float, detection: float) -> DisplayedAlternative:
    specs = _attr_specs()
    return DisplayedAlternative(
        alternative=_ref(alt_id),
        attributes=(
            Scalar(spec=specs[0].spec, value=runtime, status="observed"),
            Scalar(spec=specs[1].spec, value=detection, status="observed"),
        ),
    )


def _judgment(
    jid: str,
    left: DisplayedAlternative,
    right: DisplayedAlternative,
    outcome: JudgmentOutcome,
    *,
    recorded_hour: int = 0,
    available_hour: int = 0,
    lineage_id: str = "lin-1",
    confidence: float | None = 0.9,
) -> HumanJudgment:
    return HumanJudgment(
        schema_version=1,
        judgment=_ref(jid),
        respondent=_ref("synth-resp-1"),
        scope=_ref("ci-scope"),
        lineage=_ref(lineage_id),
        scale="ordinal_pairwise",
        left=left,
        right=right,
        outcome=outcome,
        confidence=confidence,
        recorded_at=_EPOCH + timedelta(hours=recorded_hour),
        available_at=_EPOCH + timedelta(hours=available_hour),
        information_snapshot=fingerprint({"jid": jid}),
    )


def _config(query_budget: int = 16, regularization: float = 1.0) -> PreferenceInferenceConfig:
    return PreferenceInferenceConfig(
        schema_version=1,
        reference=_ref("pref-cfg"),
        lineage=_EMPTY_LINEAGE,
        attributes=_attr_specs(),
        regularization=regularization,
        query_budget=query_budget,
    )


def _independent_gradient_norm(
    theta: tuple[float, ...],
    pairs: Sequence[tuple[tuple[float, ...], float]],
    regularization: float,
) -> float:
    """Pure-stdlib independent KKT stationarity oracle for L2 Bradley-Terry."""
    grad = [regularization * t for t in theta]
    for diff, sign in pairs:
        margin = sum(t * d for t, d in zip(theta, diff, strict=True))
        prob_wrong = 1.0 / (1.0 + math.exp(sign * margin))
        for i, d in enumerate(diff):
            grad[i] -= sign * prob_wrong * d
    return max(abs(g) for g in grad)


def test_bradley_terry_kkt_stationarity_ties_abstains_and_inconsistent_burden():
    """Verify exact KKT optimality via independent oracle while recording ties/abstains/contradictions."""
    a = _alt("a", 1.0, 0.9)
    b = _alt("b", 4.0, 0.3)
    c = _alt("c", 2.0, 0.7)
    judgments = [
        _judgment("j1", a, b, "prefer_left"),
        _judgment("j2", a, c, "prefer_left"),
        _judgment("j3", c, b, "prefer_left"),
        _judgment("j4", b, c, "tie", confidence=None),
        _judgment("j5", a, b, "abstain", confidence=None),
        # Contradictory vote on pair (a, c)
        _judgment("j6", c, a, "prefer_left"),
    ]
    owner = PreferenceLearnerOwner(_config(query_budget=10, regularization=0.5), owner=_ref("pref-own"))
    for item in judgments:
        owner.admit(item)

    # Independent KKT gradient norm must be <= 1e-9 on decisive pairs only (ties/abstains excluded)
    decisive_pairs = [
        ((1.0 - 4.0, 0.9 - 0.3), 1.0),
        ((1.0 - 2.0, 0.9 - 0.7), 1.0),
        ((2.0 - 4.0, 0.7 - 0.3), 1.0),
        ((2.0 - 1.0, 0.7 - 0.9), 1.0),
    ]
    grad_norm = _independent_gradient_norm(owner.coefficients, decisive_pairs, regularization=0.5)
    assert grad_norm <= 1e-9
    # Alternative a (fast & high detection) ranks above b (slow & low detection)
    assert owner.score(a) > owner.score(b)
    assert owner.predict_pairwise(a, b) > 0.5

    burden = owner.burden
    assert burden.queries_used == 6
    assert burden.decisive_count == 4
    assert burden.tie_count == 1
    assert burden.abstain_count == 1
    assert burden.inconsistent_pair_count == 1


def test_reference_point_achievable_impossible_aspiration_and_infeasible_mandates():
    """Verify exact Wierzbicki achievement score, impossible aspiration flag and infeasibility."""
    specs = _attr_specs()
    alts = (_alt("fast-low", 1.0, 0.5), _alt("balanced", 2.0, 0.8), _alt("slow-high", 5.0, 0.95))

    # Achievable aspiration: runtime <= 2.5, detection >= 0.75 -> 'balanced' meets both
    achievable_spec = ReferencePointSpec(
        schema_version=1,
        reference=_ref("rp-ok"),
        attributes=specs,
        aspirations=(
            Scalar(spec=specs[0].spec, value=2.5, status="observed"),
            Scalar(spec=specs[1].spec, value=0.75, status="observed"),
        ),
        weights=(0.5, 2.0),
        augmentation=0.01,
    )
    ok_res = select_reference_point_alternative(achievable_spec, alts)
    assert ok_res.status == "selected"
    assert ok_res.aspiration_feasible is True
    assert ok_res.selected == _ref("balanced")
    # Independent arithmetic: gaps for balanced = (2.0-2.5, 0.75-0.8) = (-0.5, -0.05)
    # weighted = (-0.25, -0.10); max = -0.10; sum = -0.35; score = -0.10 + 0.01 * (-0.35) = -0.1035
    assert ok_res.achievement_score is not None
    assert math.isclose(ok_res.achievement_score, -0.1035, rel_tol=1e-12)

    # Impossible aspiration: runtime <= 0.1 and detection >= 0.99 -> projects honestly
    impossible_spec = ReferencePointSpec(
        schema_version=1,
        reference=_ref("rp-imp"),
        attributes=specs,
        aspirations=(
            Scalar(spec=specs[0].spec, value=0.1, status="observed"),
            Scalar(spec=specs[1].spec, value=0.99, status="observed"),
        ),
        weights=(1.0, 5.0),
        augmentation=0.01,
    )
    imp_res = select_reference_point_alternative(impossible_spec, alts)
    assert imp_res.status == "impossible_aspiration_projected"
    assert imp_res.aspiration_feasible is False
    assert imp_res.selected is not None

    # Incompatible mandates: zero feasible alternatives -> explicit infeasible
    infeas = select_reference_point_alternative(achievable_spec, alts, feasible_flags=(False, False, False))
    assert infeas.status == "infeasible"
    assert infeas.selected is None
    assert infeas.feasible_count == 0


def test_causal_cutoff_late_lineage_isolation_and_separate_reporting():
    """Late judgments and other lineages must not leak into training; report 4 metrics separately."""
    specs = _attr_specs()
    alts = (_alt("a", 1.0, 0.9), _alt("b", 3.0, 0.6), _alt("c", 5.0, 0.2))
    judgments = [
        _judgment("j1", alts[0], alts[2], "prefer_left", recorded_hour=0, available_hour=1, lineage_id="lin-1"),
        _judgment("j2", alts[0], alts[1], "prefer_left", recorded_hour=1, available_hour=2, lineage_id="lin-1"),
        # Different lineage before AND after cutoff -> excluded from both lin-1 training and held-out
        _judgment("j-other", alts[2], alts[0], "prefer_left", recorded_hour=1, available_hour=2, lineage_id="lin-2"),
        _judgment(
            "j-other-late", alts[2], alts[0], "prefer_left", recorded_hour=8, available_hour=10, lineage_id="lin-2"
        ),
        # Late judgment after cutoff on lin-1 -> held-out only, never enters training
        _judgment("j-late", alts[1], alts[2], "prefer_left", recorded_hour=3, available_hour=10, lineage_id="lin-1"),
    ]
    rp = ReferencePointSpec(
        schema_version=1,
        reference=_ref("rp-eval"),
        attributes=specs,
        aspirations=(
            Scalar(spec=specs[0].spec, value=1.5, status="observed"),
            Scalar(spec=specs[1].spec, value=0.85, status="observed"),
        ),
        weights=(1.0, 1.0),
        augmentation=0.01,
    )
    report = evaluate_preference_protocol(
        _config(query_budget=5),
        rp,
        alts,
        judgments=judgments,
        cutoff=_EPOCH + timedelta(hours=5),
        lineage=_ref("lin-1"),
        direct_weights=(-0.5, 2.0),
        domain_objectives=(0.9, 0.6, 0.2),
    )
    assert report.evidence_disposition == "synthetic_mechanics_only"
    assert report.burden.queries_used == 2
    assert report.aspiration_feasible is True
    methods = {row.method: row for row in report.comparisons}
    assert set(methods) == {"no_preference", "direct_utility", "inferred_pairwise", "reference_point"}
    assert methods["inferred_pairwise"].held_out_judgment_accuracy == 1.0
    assert methods["no_preference"].selected_alternative == _ref("a")

    # Zero decisive training judgments -> tied scores yield symmetric 0.5 accuracy regardless of order
    zero_train_report = evaluate_preference_protocol(
        _config(query_budget=5),
        rp,
        alts,
        judgments=[
            _judgment("j-l", alts[0], alts[1], "prefer_left", recorded_hour=6, available_hour=8, lineage_id="lin-1"),
            _judgment("j-r", alts[0], alts[1], "prefer_right", recorded_hour=7, available_hour=9, lineage_id="lin-1"),
        ],
        cutoff=_EPOCH + timedelta(hours=5),
        lineage=_ref("lin-1"),
        direct_weights=(-0.5, 2.0),
        domain_objectives=(0.9, 0.6, 0.2),
    )
    zero_methods = {row.method: row for row in zero_train_report.comparisons}
    assert zero_methods["inferred_pairwise"].held_out_judgment_accuracy == 0.5

    # Mismatched feasible_flags length raises ValueError (not IndexError)
    bad_cfg = _config(query_budget=5)
    cutoff_t = _EPOCH + timedelta(hours=5)
    lin_ref = _ref("lin-1")
    with pytest.raises(ValueError, match="feasible_flags length"):
        evaluate_preference_protocol(
            bad_cfg,
            rp,
            alts,
            judgments=judgments,
            cutoff=cutoff_t,
            lineage=lin_ref,
            direct_weights=(-0.5, 2.0),
            domain_objectives=(0.9, 0.6, 0.2),
            feasible_flags=(True,),
        )

    # Non-convergence within max_iterations raises ValueError explicitly
    tight_cfg = PreferenceInferenceConfig(
        schema_version=1,
        reference=_ref("tight-cfg"),
        lineage=_EMPTY_LINEAGE,
        attributes=specs,
        regularization=0.1,
        query_budget=5,
        max_iterations=1,
        tolerance=1e-12,
    )
    tight_owner = PreferenceLearnerOwner(tight_cfg, owner=_ref("tight-own"))
    j_hard = _judgment("j-hard", alts[0], alts[2], "prefer_left")
    with pytest.raises(ValueError, match="did not converge"):
        tight_owner.admit(j_hard)

    # Small positive weights (1e-15) still pick strictly dominating alternative (no 1e-12 cutoff bias)
    tiny_rp = ReferencePointSpec(
        schema_version=1,
        reference=_ref("rp-tiny"),
        attributes=specs,
        aspirations=(
            Scalar(spec=specs[0].spec, value=1.0, status="observed"),
            Scalar(spec=specs[1].spec, value=0.9, status="observed"),
        ),
        weights=(1e-15, 1e-15),
        augmentation=0.01,
    )
    tiny_res = select_reference_point_alternative(tiny_rp, (_alt("worse", 4.0, 0.3), _alt("better", 1.0, 0.9)))
    assert tiny_res.selected == _ref("better")

    # Held-out judgment with unseen alternative scores actual displayed attributes without KeyError
    unseen_left = _alt("unseen-fast", 0.8, 0.95)
    unseen_right = _alt("unseen-slow", 6.0, 0.1)
    unseen_j = _judgment("j-unseen", unseen_left, unseen_right, "prefer_left", recorded_hour=8, available_hour=9)
    unseen_rep = evaluate_preference_protocol(
        _config(query_budget=5),
        rp,
        alts,
        judgments=[*judgments[:2], unseen_j],
        cutoff=cutoff_t,
        lineage=lin_ref,
        direct_weights=(-0.5, 2.0),
        domain_objectives=(0.9, 0.6, 0.2),
    )
    unseen_methods = {row.method: row for row in unseen_rep.comparisons}
    assert unseen_methods["inferred_pairwise"].held_out_judgment_accuracy == 1.0
    assert unseen_methods["no_preference"].held_out_judgment_accuracy is None

    # '@' delimiter collision regression: (id='a@b', version='c') != (id='a', version='b@c')
    at_owner = PreferenceLearnerOwner(_config(query_budget=5), owner=_ref("at-own"))
    j_at1 = HumanJudgment.model_validate(
        {
            **_judgment("x", alts[0], alts[1], "prefer_left").model_dump(mode="python"),
            "judgment": Reference(id="a@b", version="c"),
        }
    )
    j_at2 = HumanJudgment.model_validate(
        {
            **_judgment("y", alts[0], alts[1], "prefer_left").model_dump(mode="python"),
            "judgment": Reference(id="a", version="b@c"),
        }
    )
    at_owner.admit(j_at1)
    at_owner.admit(j_at2)
    assert at_owner.burden.queries_used == 2

    # Same alternative IDs with different displayed attribute values are distinct presentations, not contradictions
    pres_a1 = _alt("alt-x", 1.0, 0.9)
    pres_b1 = _alt("alt-y", 5.0, 0.2)
    pres_a2 = _alt("alt-x", 5.0, 0.2)
    pres_b2 = _alt("alt-y", 1.0, 0.9)
    pres_burden = compute_respondent_burden(
        [
            _judgment("pres-1", pres_a1, pres_b1, "prefer_left"),
            _judgment("pres-2", pres_a2, pres_b2, "prefer_right"),
        ],
        query_budget=5,
    )
    assert pres_burden.decisive_count == 2
    assert pres_burden.inconsistent_pair_count == 0

    # Duplicate candidates and NaN weights rejected explicitly
    with pytest.raises(ValueError):
        evaluate_preference_protocol(
            bad_cfg,
            rp,
            (alts[0], alts[0]),
            judgments=[],
            cutoff=cutoff_t,
            lineage=lin_ref,
            direct_weights=(-0.5, 2.0),
            domain_objectives=(0.9, 0.6),
        )
    with pytest.raises(ValueError, match="finite"):
        evaluate_preference_protocol(
            bad_cfg,
            rp,
            alts,
            judgments=[],
            cutoff=cutoff_t,
            lineage=lin_ref,
            direct_weights=(float("nan"), 2.0),
            domain_objectives=(0.9, 0.6, 0.2),
        )


def test_query_budget_duplicate_unit_mismatch_checkpoint_and_cold_import(tmp_path: Path):
    """Enforce query budget, duplicate rejection, unit mismatch, checkpoint restore and cold import."""
    a = _alt("a", 1.0, 0.9)
    b = _alt("b", 4.0, 0.3)
    owner = PreferenceLearnerOwner(_config(query_budget=1), owner=_ref("budget-own"))
    j1 = _judgment("j1", a, b, "prefer_left")
    owner.admit(j1)

    # Duplicate rejected atomically
    with pytest.raises(ValueError, match="Duplicate"):
        owner.admit(j1)
    # Budget exhaustion rejected atomically
    j2 = _judgment("j2", b, a, "prefer_right")
    with pytest.raises(ValueError, match="query_budget"):
        owner.admit(j2)
    assert owner.burden.queries_used == 1

    # Checkpoint round-trip + wrong owner rejection
    exported = owner.export_state().to_json()
    ckpt = tmp_path / "pref-state.json"
    ckpt.write_text(exported, encoding="utf-8")
    checked = read_algorithm_state(
        ckpt.read_text(encoding="utf-8"), payload_type=PreferenceStatePayload, expected=owner.binding
    )
    restored = PreferenceLearnerOwner(_config(query_budget=1), owner=_ref("budget-own"))
    restored.restore_state(checked)
    assert restored.export_state().to_json() == exported

    other_owner = PreferenceLearnerOwner(_config(query_budget=1), owner=_ref("other-own"))
    other_state = other_owner.export_state()
    with pytest.raises(ValueError, match="owner binding"):
        owner.restore_state(other_state)

    # Unit mismatch between left and right rejected
    bad_spec = ScalarSpec(dimension=_ref("runtime"), semantics=_ALT_UNIT, role="objective", minimum=0.0)
    bad_right = DisplayedAlternative(
        alternative=_ref("bad"),
        attributes=(
            Scalar(spec=bad_spec, value=100.0, status="observed"),
            a.attributes[1],
        ),
    )
    bad_j_data = {**j1.model_dump(mode="python"), "right": bad_right}
    with pytest.raises(ValueError, match="exact attribute schemas and units"):
        HumanJudgment.model_validate(bad_j_data)

    # Future schema version rejected
    bad_ver = json.loads(owner.config.to_json())
    bad_ver["schema_version"] = 99
    with pytest.raises(ValueError):
        PreferenceInferenceConfig.model_validate(bad_ver)

    # Cold-import boundary: no optional scientific/CLI backends imported
    probe = (
        "import sys; import coleman.learning.preference_support; "
        "bad = [m for m in ('numpy', 'polars', 'scipy', 'click', 'duckdb') if m in sys.modules]; "
        "assert not bad, bad"
    )
    res = subprocess.run([sys.executable, "-c", probe], check=False, capture_output=True, text=True)
    assert res.returncode == 0, res.stderr

    # Burden helper direct check
    b_empty = compute_respondent_burden([], 5)
    assert b_empty.queries_used == 0


def test_noneditable_installed_wheel_outside_checkout(tmp_path: Path):
    """Build and install base wheel outside checkout and execute preference learning E2E."""
    root = Path(__file__).parents[2]
    dist_dir = tmp_path / "dist"
    venv_dir = tmp_path / "venv"
    outside = tmp_path / "outside"
    outside.mkdir()
    assert not outside.is_relative_to(root)

    subprocess.run(
        ["uv", "build", "--offline", "--no-build-isolation", "--wheel", "--out-dir", str(dist_dir)],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    )
    wheels = list(dist_dir.glob("coleman-*.whl"))
    assert len(wheels) == 1
    subprocess.run(["uv", "venv", str(venv_dir), "--python", sys.executable], check=True, capture_output=True)
    subprocess.run(
        [
            "uv",
            "pip",
            "install",
            "--offline",
            "--no-index",
            "--no-deps",
            "--python",
            str(venv_dir / "bin/python"),
            str(wheels[0]),
        ],
        check=True,
        capture_output=True,
    )
    script = (
        "import sys; from datetime import UTC, datetime; from pathlib import Path; "
        "sys.path.append(sys.argv[1]); "
        "import coleman.learning.preference_support as ps; "
        "from coleman.core.identity import Reference; "
        "from coleman.core.numeric import Scalar, ScalarSpec; "
        "from coleman.core.primitives import fingerprint; "
        "from coleman.core.units import UnitSemantics; "
        "from coleman.objectives.bindings import DefinitionLineage; "
        "from coleman.learning.preference_support_contracts import ("
        "DisplayedAlternative, HumanJudgment, ObjectiveAttributeSpec, PreferenceInferenceConfig); "
        "mod_path = Path(ps.__file__).resolve(); "
        "assert mod_path.is_relative_to(Path(sys.argv[2]).resolve()), mod_path; "
        "assert not mod_path.is_relative_to(Path(sys.argv[3]).resolve()), mod_path; "
        "lin = DefinitionLineage(source=None, source_fingerprint=None, declared_at=None, supersedes=None); "
        "u = UnitSemantics(unit='1', meaning='score-v1'); "
        "sp = ScalarSpec(dimension=Reference(id='x', version='1'), semantics=u, role='objective'); "
        "cfg = PreferenceInferenceConfig(schema_version=1, reference=Reference(id='c', version='1'), "
        "lineage=lin, attributes=(ObjectiveAttributeSpec(spec=sp, direction='maximize'),)); "
        "own = ps.PreferenceLearnerOwner(cfg, owner=Reference(id='o', version='1')); "
        "a = DisplayedAlternative(alternative=Reference(id='a', version='1'), "
        "attributes=(Scalar(spec=sp, value=2.0, status='observed'),)); "
        "b = DisplayedAlternative(alternative=Reference(id='b', version='1'), "
        "attributes=(Scalar(spec=sp, value=0.5, status='observed'),)); "
        "now = datetime(2026, 3, 1, tzinfo=UTC); "
        "own.admit(HumanJudgment(schema_version=1, judgment=Reference(id='j1', version='1'), "
        "respondent=Reference(id='r', version='1'), scope=Reference(id='s', version='1'), "
        "lineage=Reference(id='l', version='1'), scale='ordinal_pairwise', left=a, right=b, "
        "outcome='prefer_left', confidence=1.0, recorded_at=now, available_at=now, "
        "information_snapshot=fingerprint({'j': 1}))); "
        "assert own.score(a) > own.score(b)"
    )
    site_pkgs = next(p for p in sys.path if p.endswith("site-packages"))
    res = subprocess.run(
        [str(venv_dir / "bin/python"), "-c", script, site_pkgs, str(venv_dir), str(root)],
        cwd=outside,
        env={"PATH": ""},
        check=False,
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, res.stderr
