"""Independent oracle, crash-recovery, OPE-rejection and installed-wheel tests for #371."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import pytest

from coleman.control import (
    ActionIntervention,
    ControlObservation,
    InventoryControlEnv,
    InventoryEnvConfig,
    check_replay_admissibility,
    commit_state_atomically,
    load_latest_committed_state,
)
from coleman.control.adapter import ACTION_CONSUME_HIGH, ACTION_PRESERVE
from coleman.core.identity import Reference
from coleman.core.numeric import Scalar, ScalarSpec
from coleman.core.primitives import fingerprint
from coleman.core.units import UnitSemantics


def _ref(identifier: str, version: str = "1") -> Reference:
    return Reference(id=identifier, version=version)


def _independent_trajectory_oracle(
    initial_inventory: int,
    horizon: int,
    actions: tuple[str, ...],
) -> tuple[list[float], float, float, bool, bool]:
    """Pure-stdlib finite-state transition oracle (independent of production code)."""
    inv = initial_inventory
    rewards: list[float] = []
    total_cost = 0.0
    terminated = False
    truncated = False
    for step_idx, action in enumerate(actions):
        if terminated or truncated:
            break
        r = 1.0 if inv > 0 else 0.0
        if action == "preserve":
            cost = 0.1
        elif action == "consume_high":
            inv = max(0, inv - 2)
            cost = 0.25
        else:
            raise ValueError(action)
        rewards.append(r)
        total_cost += cost
        terminated = inv == 0
        truncated = (not terminated) and ((step_idx + 1) >= horizon)
    return rewards, sum(rewards), total_cost, terminated, truncated


def test_identical_instantaneous_rewards_diverge_in_future_trajectories():
    """Demonstrate that preserve vs consume_high have identical step-0 reward but different returns."""
    cfg = InventoryEnvConfig(
        schema_version=1, reference=_ref("inv-env"), initial_inventory=2, max_inventory=4, horizon=2
    )

    env_preserve = InventoryControlEnv(cfg, owner=_ref("env-p"), seed=7)
    t0_p = env_preserve.step(ACTION_PRESERVE)
    t1_p = env_preserve.step(ACTION_PRESERVE)

    env_consume = InventoryControlEnv(cfg, owner=_ref("env-c"), seed=7)
    t0_c = env_consume.step(ACTION_CONSUME_HIGH)

    # Identical instantaneous reward at step 0
    assert t0_p.instantaneous_reward.value == 1.0
    assert t0_c.instantaneous_reward.value == 1.0
    # Consume_high hits natural termination (inventory == 0); preserve hits horizon truncation
    assert t0_c.terminated is True
    assert t0_c.truncated is False
    assert t1_p.terminated is False
    assert t1_p.truncated is True

    # Independent oracle parity on returns, costs, termination and truncation
    _, exp_ret_p, exp_cost_p, exp_term_p, exp_trunc_p = _independent_trajectory_oracle(2, 2, ("preserve", "preserve"))
    _, exp_ret_c, exp_cost_c, exp_term_c, exp_trunc_c = _independent_trajectory_oracle(2, 2, ("consume_high",))
    state_p = env_preserve.export_state().payload
    state_c = env_consume.export_state().payload
    assert math.isclose(state_p.cumulative_reward, exp_ret_p, rel_tol=1e-12)
    assert math.isclose(state_p.cumulative_cost, exp_cost_p, rel_tol=1e-12)
    assert state_p.terminated is exp_term_p
    assert state_p.truncated is exp_trunc_p
    assert math.isclose(state_c.cumulative_reward, exp_ret_c, rel_tol=1e-12)
    assert math.isclose(state_c.cumulative_cost, exp_cost_c, rel_tol=1e-12)
    assert state_c.terminated is exp_term_c
    assert state_c.truncated is exp_trunc_c
    assert state_p.cumulative_reward > state_c.cumulative_reward

    # Stepping a terminated or truncated episode rejects explicitly
    with pytest.raises(ValueError, match="terminated or truncated"):
        env_consume.step(ACTION_PRESERVE)
    with pytest.raises(ValueError, match="terminated or truncated"):
        env_preserve.step(ACTION_PRESERVE)


def test_replay_admissibility_rejects_stateful_ope_missing_state_and_unreconciled_effects():
    """Reject one-step OPE and independent counterfactual replay on stateful sequential regimes."""
    stateful = check_replay_admissibility("stateful_sequential")
    assert stateful.one_step_ope_supported is False
    assert stateful.independent_counterfactual_supported is False
    assert stateful.reason == "action_dependent_state_transition"

    missing = check_replay_admissibility("contextual_bandit", has_state_checkpoint=False)
    assert missing.one_step_ope_supported is False
    assert missing.reason == "missing_state_checkpoint"

    unreconciled = check_replay_admissibility("contextual_bandit", effect_status="pending_reconciliation")
    assert unreconciled.one_step_ope_supported is False
    assert unreconciled.reason == "unreconciled_external_effect"

    bandit = check_replay_admissibility("contextual_bandit")
    assert bandit.one_step_ope_supported is True
    assert bandit.independent_counterfactual_supported is True
    assert bandit.reason is None

    with pytest.raises(ValueError, match="Unknown effect_status"):
        check_replay_admissibility("contextual_bandit", effect_status="unknown")  # type: ignore[arg-type]


def test_crash_around_transition_commit_owned_rng_and_intervention_logging(tmp_path: Path):
    """Verify atomic checkpoint recovery ignores unrenamed .tmp and reproduces owned RNG exactly."""
    cfg = InventoryEnvConfig(
        schema_version=1,
        reference=_ref("inv-rng"),
        initial_inventory=4,
        max_inventory=4,
        horizon=4,
        noise_scale=0.05,
    )
    env_live = InventoryControlEnv(cfg, owner=_ref("ctrl-own"), seed=42)
    t0 = env_live.step(
        ACTION_CONSUME_HIGH,
        constraint_override=(ACTION_PRESERVE, "safety-inventory-floor"),
        effect_status="reconciled",
    )
    assert t0.action.proposed_action == ACTION_CONSUME_HIGH
    assert t0.action.executed_action == ACTION_PRESERVE
    assert t0.action.intervened is True
    assert t0.action.intervention_reason == "safety-inventory-floor"
    assert t0.effect_status == "reconciled"

    ckpt_dir = tmp_path / "ctrl-ckpt"
    commit_state_atomically(ckpt_dir, 999_999, env_live.export_state())
    # Simulate crash mid-write of generation 1_000_000 (unrenamed partial .tmp left on disk)
    crashed_tmp = ckpt_dir / "step-1000000.json.tmp"
    crashed_tmp.write_text('{"schema_version": 1, "partial": true', encoding="utf-8")

    # Reject bool generation explicitly
    live_state = env_live.export_state()
    with pytest.raises(ValueError, match="positive integer"):
        commit_state_atomically(ckpt_dir, True, live_state)

    recovered_state = load_latest_committed_state(ckpt_dir, expected_binding=env_live.binding)
    env_restarted = InventoryControlEnv(cfg, owner=_ref("ctrl-own"), seed=999)
    env_restarted.restore_state(recovered_state)
    assert crashed_tmp.exists()

    # Exact bit-for-bit owned RNG continuation parity after restart
    t1_live = env_live.step(ACTION_PRESERVE)
    t1_restarted = env_restarted.step(ACTION_PRESERVE)
    assert t1_restarted.instantaneous_reward.value == t1_live.instantaneous_reward.value
    assert t1_restarted.rng_state_digest == t1_live.rng_state_digest
    assert env_restarted.export_state().to_json() == env_live.export_state().to_json()

    # Commit generation 1_000_000 and verify numeric sort selects 1_000_000 over 999_999
    final_state = env_live.export_state()
    commit_state_atomically(ckpt_dir, 1_000_000, final_state)
    latest_after = load_latest_committed_state(ckpt_dir, expected_binding=env_live.binding)
    assert latest_after.payload.step == 2
    # Duplicate generation commit rejected immutably (concurrent writer safety)
    with pytest.raises(FileExistsError):
        commit_state_atomically(ckpt_dir, 1_000_000, final_state)


def test_missing_state_bad_intervention_future_version_and_cold_import():
    """Reject missing inventory state, inconsistent interventions, unknown versions and backend imports."""
    inv_spec = ScalarSpec(
        dimension=_ref("inventory"),
        semantics=UnitSemantics(unit="1", meaning="units-v1"),
        role="feature",
    )
    missing_inv = Scalar(spec=inv_spec, value=None, status="unavailable")
    now = datetime(2026, 4, 1, tzinfo=UTC)
    fp = fingerprint({"s": 0})
    with pytest.raises(ValueError, match="observed finite inventory state"):
        ControlObservation(
            schema_version=1,
            step=0,
            state_id="inv-missing",
            inventory=missing_inv,
            state_fingerprint=fp,
            observed_at=now,
            source="modeled_simulator",
        )

    with pytest.raises(ValueError, match="intervention_reason"):
        ActionIntervention(
            proposed_action=ACTION_CONSUME_HIGH,
            executed_action=ACTION_PRESERVE,
            intervened=True,
            intervention_reason=None,
        )

    with pytest.raises(ValueError, match="intervention_reason=None"):
        ActionIntervention(
            proposed_action=ACTION_PRESERVE,
            executed_action=ACTION_PRESERVE,
            intervened=False,
            intervention_reason="unexpected-reason",
        )

    cfg = InventoryEnvConfig(schema_version=1, reference=_ref("cfg-v"))
    env_check = InventoryControlEnv(cfg, owner=_ref("inv-check"))
    payload_cls = type(env_check.export_state().payload)
    bad_state_data = {**env_check.export_state().payload.model_dump(mode="python"), "inventory_level": 99}
    with pytest.raises(ValueError, match="max_inventory"):
        payload_cls.model_validate(bad_state_data)

    bad_draws_data = {**env_check.export_state().payload.model_dump(mode="python"), "rng_draws": 100}
    with pytest.raises(ValueError, match="rng_draws"):
        payload_cls.model_validate(bad_draws_data)

    bad_source_cfg = {**cfg.model_dump(mode="python"), "source": "observed_external"}
    with pytest.raises(ValueError):
        InventoryEnvConfig.model_validate(bad_source_cfg)
    bad_ver = json.loads(cfg.to_json())
    bad_ver["schema_version"] = 99
    with pytest.raises(ValueError):
        InventoryEnvConfig.model_validate(bad_ver)

    probe = (
        "import sys; import coleman.control; "
        "bad = [m for m in ('numpy', 'polars', 'scipy', 'click', 'duckdb', 'gymnasium') if m in sys.modules]; "
        "assert not bad, bad"
    )
    res = subprocess.run([sys.executable, "-c", probe], check=False, capture_output=True, text=True)
    assert res.returncode == 0, res.stderr


def test_noneditable_installed_wheel_outside_checkout(tmp_path: Path):
    """Install base wheel outside checkout and run stateful control E2E without checkout shadowing."""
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
        "import sys; from pathlib import Path; "
        "sys.path.append(sys.argv[1]); "
        "import coleman.control as ctrl; "
        "from coleman.control.adapter import ACTION_CONSUME_HIGH, ACTION_PRESERVE; "
        "from coleman.core.identity import Reference; "
        "mod_path = Path(ctrl.__file__).resolve(); "
        "assert mod_path.is_relative_to(Path(sys.argv[2]).resolve()), mod_path; "
        "assert not mod_path.is_relative_to(Path(sys.argv[3]).resolve()), mod_path; "
        "verdict = ctrl.check_replay_admissibility('stateful_sequential'); "
        "assert verdict.one_step_ope_supported is False; "
        "cfg = ctrl.InventoryEnvConfig(schema_version=1, reference=Reference(id='e', version='1'), "
        "initial_inventory=2, max_inventory=4, horizon=2); "
        "env = ctrl.InventoryControlEnv(cfg, owner=Reference(id='o', version='1'), seed=1); "
        "t0 = env.step(ACTION_PRESERVE); t1 = env.step(ACTION_CONSUME_HIGH); "
        "assert t0.instantaneous_reward.value == 1.0 and t1.terminated is True"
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
