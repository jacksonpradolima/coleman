"""Independent oracle, causal replay and boundary tests for hierarchical task pooling (#376)."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from coleman.core.actions import Weight
from coleman.core.identity import Reference
from coleman.core.numeric import Scalar, ScalarSpec
from coleman.core.units import UnitSemantics
from coleman.learning.pooling import (
    HierarchicalHedgeOwner,
    evaluate_pooling_protocol,
    select_pooling_strength,
)
from coleman.learning.pooling_contracts import (
    HierarchicalPoolingConfig,
    PoolingEvaluationProtocol,
    PoolingMode,
    PoolingStatePayload,
    TaskObservation,
    TaskSchema,
)
from coleman.objectives.bindings import DefinitionLineage
from coleman.objectives.preferences import COEFFICIENT_SEMANTICS, InitialPrior
from coleman.state.codec import read_algorithm_state

_EMPTY_LINEAGE = DefinitionLineage(source=None, source_fingerprint=None, declared_at=None, supersedes=None)
_EPOCH = datetime(2026, 2, 1, tzinfo=UTC)
_LOSS_UNIT = UnitSemantics(unit="1", meaning="bounded-task-loss-v1")
_ALT_UNIT = UnitSemantics(unit="ms", meaning="latency-milliseconds-v1")


def _ref(identifier: str, version: str = "1") -> Reference:
    return Reference(id=identifier, version=version)


def _members() -> tuple[Reference, ...]:
    return (_ref("exp-a"), _ref("exp-b"), _ref("exp-c"))


def _prior(members: tuple[Reference, ...], vals: tuple[float, ...], suffix: str) -> InitialPrior:
    return InitialPrior(
        schema_version=1,
        reference=_ref(f"prior-{suffix}"),
        lineage=_EMPTY_LINEAGE,
        weights=tuple(Weight(member=m, value=v) for m, v in zip(members, vals, strict=True)),
        profile="binary64-simplex-v1",
        semantics=COEFFICIENT_SEMANTICS,
    )


def _config(
    mode: PoolingMode = "partially_pooled",
    shrinkage: float = 2.0,
    task_ids: tuple[str, ...] = ("task-a", "task-b", "task-c"),
    *,
    learning_rate: float = 1.0,
    deduplicate: bool = True,
    priors: Mapping[str, tuple[float, ...]] | None = None,
) -> HierarchicalPoolingConfig:
    members = _members()
    uniform = (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)
    schemas = tuple(
        TaskSchema(
            schema_version=1,
            task=_ref(tid),
            outcome_semantics=_LOSS_UNIT,
            horizon=_ref("h-1d"),
            preference=_ref(f"pref-{tid}"),
            prior=_prior(members, (priors or {}).get(tid, uniform), tid),
        )
        for tid in task_ids
    )
    return HierarchicalPoolingConfig(
        schema_version=1,
        reference=_ref("pool-cfg"),
        lineage=_EMPTY_LINEAGE,
        mode=mode,
        members=members,
        learning_rate=learning_rate,
        shrinkage=0.0 if mode == "separate" else shrinkage,
        shared_outcome_semantics=_LOSS_UNIT if mode != "separate" else None,
        shared_horizon=_ref("h-1d") if mode != "separate" else None,
        deduplicate_shared_events=deduplicate,
        tasks=schemas,
    )


def _obs(
    task_id: str,
    event_id: str,
    group_id: str,
    step: int,
    losses: tuple[float | None, ...],
    *,
    semantics: UnitSemantics = _LOSS_UNIT,
    horizon: str = "h-1d",
    preference: str | None = None,
) -> TaskObservation:
    members = _members()
    scalars = tuple(
        Scalar(
            spec=ScalarSpec(dimension=m, semantics=semantics, role="loss", minimum=0.0, maximum=1.0),
            value=val,
            status="observed" if val is not None else "unavailable",
        )
        for m, val in zip(members, losses, strict=True)
    )
    return TaskObservation(
        schema_version=1,
        task=_ref(task_id),
        source_event=_ref(event_id),
        dependency_group=_ref(group_id),
        observed_at=_EPOCH + timedelta(hours=step),
        outcome_semantics=semantics,
        horizon=_ref(horizon),
        preference=_ref(preference or f"pref-{task_id}"),
        losses=scalars,
    )


def _independent_hedge_oracle(
    prior: tuple[float, ...],
    scores: tuple[float, ...],
    eta: float,
) -> tuple[float, ...]:
    """Pure-stdlib independent Hedge softmax oracle (no production helpers)."""
    raw = [p * math.exp(-eta * s) for p, s in zip(prior, scores, strict=True)]
    total = sum(raw)
    return tuple(v / total for v in raw)


def test_exact_arithmetic_against_independent_oracle_across_all_three_modes():
    """Verify separate, pooled and partially_pooled weights to 1e-12 vs independent oracle."""
    priors = {"task-a": (0.5, 0.25, 0.25), "task-b": (0.2, 0.3, 0.5)}
    o1 = _obs("task-a", "ev-1", "grp-1", 0, (0.0, 1.0, 0.5))
    o2 = _obs("task-a", "ev-2", "grp-1", 1, (0.2, 0.8, 0.6))
    o3 = _obs("task-b", "ev-3", "grp-2", 2, (0.4, 0.4, 0.8))

    # Separate mode: task-b sees only o3 -> L_b = (0.4, 0.4, 0.8)
    sep = HierarchicalHedgeOwner(_config("separate", 0.0, ("task-a", "task-b"), priors=priors), owner=_ref("o-sep"))
    for o in (o1, o2, o3):
        sep.observe(o)
    sep_dec = sep.weights(_ref("task-b"))
    expected_sep = _independent_hedge_oracle(priors["task-b"], (0.4, 0.4, 0.8), 1.0)
    for actual, exp in zip((w.value for w in sep_dec.weights), expected_sep, strict=True):
        assert math.isclose(actual, exp, rel_tol=1e-12)
    assert sep_dec.effective_shrinkage_ratio == 0.0
    assert sep.contributing_events(_ref("task-b")) == frozenset({"ev-3@1"})
    assert sep_dec.preference == _ref("pref-task-b")

    # Pooled mode: task-b uses shared L_shared = (0.6, 2.2, 1.9) with its OWN prior pi_b
    pooled = HierarchicalHedgeOwner(_config("pooled", 0.0, ("task-a", "task-b"), priors=priors), owner=_ref("o-pool"))
    for o in (o1, o2, o3):
        pooled.observe(o)
    pool_dec = pooled.weights(_ref("task-b"))
    expected_pool = _independent_hedge_oracle(priors["task-b"], (0.6, 2.2, 1.9), 1.0)
    for actual, exp in zip((w.value for w in pool_dec.weights), expected_pool, strict=True):
        assert math.isclose(actual, exp, rel_tol=1e-12)
    assert pool_dec.effective_shrinkage_ratio == 1.0
    assert pooled.contributing_events(_ref("task-b")) == frozenset({"ev-1@1", "ev-2@1", "ev-3@1"})

    # Partially pooled (tau=3.0): S_b = L_b + 3 * (L_shared / 3) = (0.4+0.6, 0.4+2.2, 0.8+1.9) = (1.0, 2.6, 2.7)
    part = HierarchicalHedgeOwner(
        _config("partially_pooled", 3.0, ("task-a", "task-b"), priors=priors), owner=_ref("o-part")
    )
    for o in (o1, o2, o3):
        part.observe(o)
    part_dec = part.weights(_ref("task-b"))
    expected_part = _independent_hedge_oracle(priors["task-b"], (1.0, 2.6, 2.7), 1.0)
    for actual, exp in zip((w.value for w in part_dec.weights), expected_part, strict=True):
        assert math.isclose(actual, exp, rel_tol=1e-12)
    assert math.isclose(part_dec.effective_shrinkage_ratio, 3.0 / (1.0 + 3.0), rel_tol=1e-12)


def test_incompatible_scales_horizons_and_task_preferences_are_rejected():
    """Reject pooling across incompatible scales/horizons and never pool task preferences."""
    members = _members()
    uniform = (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)
    t1 = TaskSchema(
        schema_version=1,
        task=_ref("t1"),
        outcome_semantics=_LOSS_UNIT,
        horizon=_ref("h-1d"),
        preference=_ref("pref-1"),
        prior=_prior(members, uniform, "t1"),
    )
    t2_bad_scale = TaskSchema(
        schema_version=1,
        task=_ref("t2"),
        outcome_semantics=_ALT_UNIT,
        horizon=_ref("h-1d"),
        preference=_ref("pref-2"),
        prior=_prior(members, uniform, "t2"),
    )
    t2_bad_horizon = TaskSchema(
        schema_version=1,
        task=_ref("t2"),
        outcome_semantics=_LOSS_UNIT,
        horizon=_ref("h-7d"),
        preference=_ref("pref-2"),
        prior=_prior(members, uniform, "t2h"),
    )

    # Incompatible scale rejected for pooled/partially_pooled, allowed in separate
    bad_scale_ref = _ref("bad-scale")
    shared_h = _ref("h-1d")
    with pytest.raises(ValueError, match="Incompatible task outcome semantics or horizon"):
        HierarchicalPoolingConfig(
            schema_version=1,
            reference=bad_scale_ref,
            lineage=_EMPTY_LINEAGE,
            mode="partially_pooled",
            members=members,
            learning_rate=1.0,
            shrinkage=1.0,
            shared_outcome_semantics=_LOSS_UNIT,
            shared_horizon=shared_h,
            tasks=(t1, t2_bad_scale),
        )
    bad_horizon_ref = _ref("bad-horizon")
    with pytest.raises(ValueError, match="Incompatible task outcome semantics or horizon"):
        HierarchicalPoolingConfig(
            schema_version=1,
            reference=bad_horizon_ref,
            lineage=_EMPTY_LINEAGE,
            mode="pooled",
            members=members,
            learning_rate=1.0,
            shrinkage=0.0,
            shared_outcome_semantics=_LOSS_UNIT,
            shared_horizon=shared_h,
            tasks=(t1, t2_bad_horizon),
        )

    # Separate mode permits heterogeneous task scales/horizons independently
    sep_cfg = HierarchicalPoolingConfig(
        schema_version=1,
        reference=_ref("sep-hetero"),
        lineage=_EMPTY_LINEAGE,
        mode="separate",
        members=members,
        learning_rate=1.0,
        shrinkage=0.0,
        shared_outcome_semantics=None,
        shared_horizon=None,
        tasks=(t1, t2_bad_scale),
    )
    owner = HierarchicalHedgeOwner(sep_cfg, owner=_ref("o-sep-h"))
    assert owner.weights(_ref("t1")).preference == _ref("pref-1")
    assert owner.weights(_ref("t2")).preference == _ref("pref-2")

    # Mismatched observation preference rejected atomically
    bad_pref_obs = _obs("t1", "ev-bad", "g1", 0, (0.1, 0.2, 0.3), preference="pref-2")
    with pytest.raises(ValueError, match="preference"):
        owner.observe(bad_pref_obs)
    assert owner.total_observations == 0


def test_duplicate_source_events_preserve_independent_evidence_and_deduplicate_shared_pool():
    """Repeated views of one source_event across tasks must not inflate independent counts."""
    owner = HierarchicalHedgeOwner(_config("partially_pooled", 2.0, ("task-a", "task-b")), owner=_ref("o-dup"))
    # Same source_event 'ev-shared' viewed by task-a and task-b
    obs_a = _obs("task-a", "ev-shared", "grp-shared", 0, (0.0, 1.0, 1.0))
    obs_b = _obs("task-b", "ev-shared", "grp-shared", 0, (0.0, 1.0, 1.0))
    owner.observe(obs_a)
    owner.observe(obs_b)

    assert owner.total_observations == 2
    assert owner.independent_source_events == 1
    assert owner.independent_dependency_groups == 1
    # Shared cumulative loss counted ev-shared once, not twice
    payload = owner.export_state().payload
    assert payload.shared.observation_counts == (1, 1, 1)
    assert payload.shared.cumulative_losses == (0.0, 1.0, 1.0)

    # Duplicate (task, source_event) rejected atomically
    with pytest.raises(ValueError, match="Duplicate source_event"):
        owner.observe(obs_a)
    assert owner.total_observations == 2


def test_missing_experts_skip_unobserved_entries_without_zero_imputation():
    """Unavailable expert loss must not increment count or impute 0.0."""
    owner = HierarchicalHedgeOwner(_config("partially_pooled", 1.0, ("task-a",)), owner=_ref("o-miss"))
    obs = _obs("task-a", "ev-m1", "grp-1", 0, (0.2, None, 0.8))
    owner.observe(obs)
    payload = owner.export_state().payload
    assert payload.tasks[0].observation_counts == (1, 0, 1)
    assert payload.tasks[0].cumulative_losses == (0.2, 0.0, 0.8)
    assert payload.shared.observation_counts == (1, 0, 1)


def test_homogeneous_heterogeneous_no_transfer_and_shrinkage_sensitivity():
    """Compare homogeneous positive transfer, heterogeneous negative-transfer fallback and no-transfer."""
    protocol = PoolingEvaluationProtocol(
        schema_version=1,
        reference=_ref("eval-proto"),
        candidate_shrinkages=(0.0, 0.5, 2.0, 8.0),
        training_tasks=(_ref("task-a"), _ref("task-b")),
        held_out_tasks=(_ref("task-c"),),
        training_cutoff=_EPOCH + timedelta(hours=10),
        max_task_harm=0.05,
        min_independent_events=4,
    )
    base_cfg = _config("partially_pooled", 1.0, ("task-a", "task-b", "task-c"), learning_rate=2.0)

    # 1. Homogeneous tasks: exp-a always best (0.05), exp-b/c worse (0.9); held-out task-c benefits on cold start
    homo_obs = (
        [_obs("task-a", f"h-a-{i}", f"g-{i}", i, (0.05, 0.9, 0.9)) for i in range(6)]
        + [_obs("task-b", f"h-b-{i}", f"g-{i + 10}", i, (0.05, 0.9, 0.9)) for i in range(6)]
        + [_obs("task-c", f"h-c-{i}", f"g-{i + 20}", 12 + i, (0.05, 0.9, 0.9)) for i in range(3)]
    )
    homo_report = evaluate_pooling_protocol(base_cfg, protocol, homo_obs)
    sep_h = next(s for s in homo_report.summaries if s.mode == "separate")
    part_h = next(s for s in homo_report.summaries if s.mode == "partially_pooled")
    assert homo_report.selected_shrinkage > 0.0
    assert part_h.held_out_mean_loss is not None
    assert sep_h.held_out_mean_loss is not None
    assert part_h.held_out_mean_loss < sep_h.held_out_mean_loss
    assert homo_report.selected_mode in {"pooled", "partially_pooled"}
    assert homo_report.independent_source_events == 15

    # 2. Heterogeneous / adversarial held-out task: train favors exp-a, held-out favors exp-c -> negative transfer!
    hetero_obs = (
        [_obs("task-a", f"x-a-{i}", f"xg-{i}", i, (0.05, 0.9, 0.9)) for i in range(6)]
        + [_obs("task-b", f"x-b-{i}", f"xg-{i + 10}", i, (0.05, 0.9, 0.9)) for i in range(6)]
        + [_obs("task-c", f"x-c-{i}", f"xg-{i + 20}", 12 + i, (0.95, 0.9, 0.05)) for i in range(3)]
    )
    hetero_report = evaluate_pooling_protocol(base_cfg, protocol, hetero_obs)
    pooled_x = next(s for s in hetero_report.summaries if s.mode == "pooled")
    assert pooled_x.harm_exceeded is True
    assert pooled_x.worst_task_harm is not None
    assert pooled_x.worst_task_harm > protocol.max_task_harm
    assert hetero_report.selected_mode == "separate"

    # 3. No-transfer (symmetric equal losses): separate retained conservatively
    notransfer_obs = (
        [_obs("task-a", f"n-a-{i}", f"ng-{i}", i, (0.5, 0.5, 0.5)) for i in range(4)]
        + [_obs("task-b", f"n-b-{i}", f"ng-{i + 10}", i, (0.5, 0.5, 0.5)) for i in range(4)]
        + [_obs("task-c", f"n-c-{i}", f"ng-{i + 20}", 12 + i, (0.5, 0.5, 0.5)) for i in range(2)]
    )
    nt_report = evaluate_pooling_protocol(base_cfg, protocol, notransfer_obs)
    assert nt_report.selected_shrinkage == 0.0
    assert nt_report.selected_mode == "separate"

    # 4. Training-only fitting check: mutating held-out losses never changes selected_shrinkage
    tau_homo = select_pooling_strength(base_cfg, protocol, homo_obs)
    tau_hetero = select_pooling_strength(base_cfg, protocol, hetero_obs)
    assert tau_homo == tau_hetero

    # 5. Insufficient independent events triggers conservative fallback to separate
    strict_proto = PoolingEvaluationProtocol.model_validate(
        {**protocol.model_dump(mode="python"), "min_independent_events": 100}
    )
    insuff_report = evaluate_pooling_protocol(base_cfg, strict_proto, homo_obs)
    assert insuff_report.selected_mode == "separate"
    assert insuff_report.selection_reason == "insufficient_independent_events_fallback_to_separate"


def test_checkpoint_round_trip_future_version_rejection_and_cold_import_boundary(tmp_path: Path):
    """Verify deterministic state restore, future-version/nonfinite rejection and zero-backend import."""
    cfg = _config("partially_pooled", 2.0, ("task-a", "task-b"))
    owner = HierarchicalHedgeOwner(cfg, owner=_ref("ckpt-owner"))
    owner.observe(_obs("task-a", "ev-1", "g1", 0, (0.1, 0.9, 0.4)))
    owner.observe(_obs("task-b", "ev-2", "g2", 1, (0.3, 0.2, 0.7)))

    exported = owner.export_state().to_json()
    ckpt = tmp_path / "pooling-state.json"
    ckpt.write_text(exported, encoding="utf-8")

    checked = read_algorithm_state(
        ckpt.read_text(encoding="utf-8"),
        payload_type=PoolingStatePayload,
        expected=owner.binding,
    )
    restored = HierarchicalHedgeOwner(cfg, owner=_ref("ckpt-owner"))
    restored.restore_state(checked)
    assert restored.export_state().to_json() == exported
    assert restored.weights(_ref("task-b")).to_json() == owner.weights(_ref("task-b")).to_json()

    # Future schema version rejected
    bad_ver = json.loads(cfg.to_json())
    bad_ver["schema_version"] = 99
    with pytest.raises(ValueError):
        HierarchicalPoolingConfig.model_validate(bad_ver)

    # Nonfinite shrinkage rejected
    bad_nan = cfg.model_dump(mode="python")
    bad_nan["shrinkage"] = float("nan")
    with pytest.raises(ValueError):
        HierarchicalPoolingConfig.model_validate(bad_nan)

    # Cold-import boundary: importing coleman.learning.pooling pulls no optional scientific/CLI backends
    probe = (
        "import sys; import coleman.learning.pooling; "
        "bad = [m for m in ('numpy', 'polars', 'scipy', 'click', 'duckdb') if m in sys.modules]; "
        "assert not bad, bad"
    )
    res = subprocess.run([sys.executable, "-c", probe], check=False, capture_output=True, text=True)
    assert res.returncode == 0, res.stderr


def test_contract_and_owner_rejection_edge_cases():
    """Cover remaining schema, protocol, payload, restore and empty-stream validation guards."""
    cfg = _config("partially_pooled", 1.0, ("task-a", "task-b"))
    assert cfg.task_schema(_ref("task-a")).task == _ref("task-a")
    unknown_task = _ref("task-z")
    with pytest.raises(ValueError, match="Unknown pooling task"):
        cfg.task_schema(unknown_task)

    owner = HierarchicalHedgeOwner(cfg, owner=_ref("edge-owner"))
    with pytest.raises(ValueError, match="Unknown pooling task"):
        owner.weights(unknown_task)

    # Separate mode with non-zero shrinkage rejected
    bad_sep_data = {**cfg.model_dump(mode="python"), "mode": "separate", "shrinkage": 1.0}
    with pytest.raises(ValueError, match="Separate mode requires shrinkage == 0.0"):
        HierarchicalPoolingConfig.model_validate(bad_sep_data)

    # Pooled mode without shared_outcome_semantics rejected
    bad_pool_data = {**cfg.model_dump(mode="python"), "shared_outcome_semantics": None}
    with pytest.raises(ValueError, match="require shared outcome semantics and horizon"):
        HierarchicalPoolingConfig.model_validate(bad_pool_data)

    # Mismatched observation scale/horizon & dimension order rejected
    bad_scale_obs = _obs("task-a", "ev-s", "g1", 0, (0.1, 0.2, 0.3), semantics=_ALT_UNIT)
    with pytest.raises(ValueError, match="outcome semantics or horizon"):
        owner.observe(bad_scale_obs)

    reordered_losses = tuple(reversed(_obs("task-a", "ev-r", "g1", 0, (0.1, 0.2, 0.3)).losses))
    bad_dim_obs = TaskObservation.model_validate(
        {**_obs("task-a", "ev-r", "g1", 0, (0.1, 0.2, 0.3)).model_dump(mode="python"), "losses": reordered_losses}
    )
    with pytest.raises(ValueError, match="dimensions must match"):
        owner.observe(bad_dim_obs)

    # Non-loss role, out-of-range loss, and unavailable with non-None value rejected
    bad_role = Scalar(
        spec=ScalarSpec(dimension=_ref("exp-a"), semantics=_LOSS_UNIT, role="objective"),
        value=0.5,
        status="observed",
    )
    base_obs = _obs("task-a", "ev-v", "g1", 0, (0.1, 0.2, 0.3)).model_dump(mode="python")
    with pytest.raises(ValueError, match="role='loss'"):
        TaskObservation.model_validate({**base_obs, "losses": (bad_role, *base_obs["losses"][1:])})

    bad_range = Scalar(
        spec=ScalarSpec(dimension=_ref("exp-a"), semantics=_LOSS_UNIT, role="loss", minimum=-1.0, maximum=2.0),
        value=1.5,
        status="observed",
    )
    bad_range_obs = {**base_obs, "losses": (bad_range, *base_obs["losses"][1:])}
    with pytest.raises(ValueError, match="lie in"):
        TaskObservation.model_validate(bad_range_obs)

    bad_unit_scalar = Scalar(
        spec=ScalarSpec(dimension=_ref("exp-a"), semantics=_ALT_UNIT, role="loss", minimum=0.0, maximum=1.0),
        value=0.4,
        status="observed",
    )
    bad_unit_obs = {**base_obs, "losses": (bad_unit_scalar, *base_obs["losses"][1:])}
    with pytest.raises(ValueError, match="scalar semantics must match"):
        TaskObservation.model_validate(bad_unit_obs)

    # Protocol validation: overlapping train/held-out, negative shrinkage, missing 0.0, duplicate shrinkages
    base_proto = {
        "schema_version": 1,
        "reference": _ref("p"),
        "candidate_shrinkages": (0.0, 1.0),
        "training_tasks": (_ref("task-a"),),
        "held_out_tasks": (_ref("task-b"),),
        "training_cutoff": _EPOCH,
        "max_task_harm": 0.1,
        "min_independent_events": 1,
    }
    overlap_proto = {**base_proto, "held_out_tasks": (_ref("task-a"),)}
    with pytest.raises(ValueError, match="disjoint"):
        PoolingEvaluationProtocol.model_validate(overlap_proto)
    neg_proto = {**base_proto, "candidate_shrinkages": (-1.0, 0.0)}
    with pytest.raises(ValueError, match="non-negative"):
        PoolingEvaluationProtocol.model_validate(neg_proto)
    no_zero_proto = {**base_proto, "candidate_shrinkages": (1.0, 2.0)}
    with pytest.raises(ValueError, match="include 0.0"):
        PoolingEvaluationProtocol.model_validate(no_zero_proto)
    dup_proto = {**base_proto, "candidate_shrinkages": (0.0, 1.0, 1.0)}
    with pytest.raises(ValueError, match="unique"):
        PoolingEvaluationProtocol.model_validate(dup_proto)

    # Restore rejects mismatched owner binding
    other_owner = HierarchicalHedgeOwner(cfg, owner=_ref("other-owner"))
    other_state = other_owner.export_state()
    with pytest.raises(ValueError, match="owner binding"):
        owner.restore_state(other_state)

    # Empty eligible stream returns 0.0 shrinkage; all-missing observation produces None mean_loss
    valid_proto = PoolingEvaluationProtocol.model_validate(base_proto)
    assert select_pooling_strength(cfg, valid_proto, []) == 0.0
    all_missing = _obs("task-a", "ev-all-miss", "g1", 1, (None, None, None))
    rep = evaluate_pooling_protocol(cfg, valid_proto, [all_missing])
    assert rep.selected_mode == "separate"


def test_noneditable_installed_wheel_outside_checkout(tmp_path: Path):
    """Build and install base wheel into an isolated venv outside checkout and run pooling E2E."""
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
        "import coleman.learning.pooling as p; "
        "from coleman.core.actions import Weight; "
        "from coleman.core.identity import Reference; "
        "from coleman.core.numeric import Scalar, ScalarSpec; "
        "from coleman.core.units import UnitSemantics; "
        "from coleman.learning.pooling_contracts import HierarchicalPoolingConfig, TaskObservation, TaskSchema; "
        "from coleman.objectives.bindings import DefinitionLineage; "
        "from coleman.objectives.preferences import COEFFICIENT_SEMANTICS, InitialPrior; "
        "mod_path = Path(p.__file__).resolve(); "
        "venv_path = Path(sys.argv[2]).resolve(); "
        "root_path = Path(sys.argv[3]).resolve(); "
        "assert mod_path.is_relative_to(venv_path), mod_path; "
        "assert not mod_path.is_relative_to(root_path), mod_path; "
        "lin = DefinitionLineage(source=None, source_fingerprint=None, declared_at=None, supersedes=None); "
        "u = UnitSemantics(unit='1', meaning='loss-v1'); "
        "m = (Reference(id='a', version='1'), Reference(id='b', version='1')); "
        "pr = InitialPrior(schema_version=1, reference=Reference(id='pr', version='1'), lineage=lin, "
        "weights=(Weight(member=m[0], value=0.5), Weight(member=m[1], value=0.5)), "
        "profile='binary64-simplex-v1', semantics=COEFFICIENT_SEMANTICS); "
        "ts = TaskSchema(schema_version=1, task=Reference(id='t1', version='1'), outcome_semantics=u, "
        "horizon=Reference(id='h', version='1'), preference=Reference(id='pf', version='1'), prior=pr); "
        "cfg = HierarchicalPoolingConfig(schema_version=1, reference=Reference(id='c', version='1'), lineage=lin, "
        "mode='partially_pooled', members=m, learning_rate=1.0, shrinkage=1.0, "
        "shared_outcome_semantics=u, shared_horizon=Reference(id='h', version='1'), tasks=(ts,)); "
        "owner = p.HierarchicalHedgeOwner(cfg, owner=Reference(id='own', version='1')); "
        "obs = TaskObservation(schema_version=1, task=ts.task, source_event=Reference(id='e1', version='1'), "
        "dependency_group=Reference(id='g1', version='1'), observed_at=datetime(2026, 2, 1, tzinfo=UTC), "
        "outcome_semantics=u, horizon=ts.horizon, preference=ts.preference, "
        "losses=(Scalar(spec=ScalarSpec(dimension=m[0], semantics=u, role='loss', minimum=0.0, maximum=1.0), "
        "value=0.1, status='observed'), "
        "Scalar(spec=ScalarSpec(dimension=m[1], semantics=u, role='loss', minimum=0.0, maximum=1.0), "
        "value=0.9, status='observed'))); "
        "owner.observe(obs); dec = owner.weights(ts.task); "
        "assert dec.weights[0].value > dec.weights[1].value; "
        "restored = p.HierarchicalHedgeOwner(cfg, owner=Reference(id='own', version='1')); "
        "restored.restore_state(owner.export_state()); "
        "assert restored.weights(ts.task).to_json() == dec.to_json()"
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
