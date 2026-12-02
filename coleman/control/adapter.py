"""Gymnasium-comparable stateful control adapter and replay admissibility guard (#371).

Provides a deterministic, owned-RNG finite-state controlled inventory
environment demonstrating that identical instantaneous rewards can imply
different future trajectories, explicit terminated vs truncated semantics,
proposed vs executed action interventions, atomic checkpoint persistence, and
explicit rejection of one-step OPE / independent counterfactual replay for
stateful sequential regimes.
"""

from __future__ import annotations

import math
import os
import random
import re
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path

from coleman.control.contracts import (
    ActionIntervention,
    ControlAdapterState,
    ControlObservation,
    ControlTransition,
    EffectReconciliationStatus,
    InventoryEnvConfig,
    ProblemRegime,
    ReplayAdmissibilityResult,
)
from coleman.core.identity import Reference
from coleman.core.numeric import Scalar, ScalarSpec
from coleman.core.primitives import fingerprint
from coleman.objectives.bindings import DefinitionBinding
from coleman.state.codec import read_algorithm_state
from coleman.state.contracts import AlgorithmState, StateBinding

CONTROL_CODEC = Reference(id="stateful-control-adapter-state", version="1")
CONTROL_IMPLEMENTATION = DefinitionBinding(
    reference=Reference(id="finite-inventory-control-adapter", version="1"),
    definition_fingerprint=fingerprint(
        {
            "family": "gymnasium-comparable-finite-state-inventory-control",
            "actions": ["preserve", "consume_high"],
            "termination": "inventory_level == 0",
            "truncation": "step >= horizon and not terminated",
            "ope_counterfactual": "rejected_for_stateful_sequential",
            "external_effects": "explicit_reconciliation_no_exactly_once_claim",
        }
    ),
)

_EPOCH = datetime(2026, 4, 1, tzinfo=UTC)
ACTION_PRESERVE = Reference(id="preserve", version="1")
ACTION_CONSUME_HIGH = Reference(id="consume_high", version="1")
_VALID_ACTIONS = (ACTION_PRESERVE, ACTION_CONSUME_HIGH)
_VALID_EFFECT_STATUSES = frozenset({"local_only", "pending_reconciliation", "reconciled", "reconciliation_failed"})
_CHECKPOINT_RE = re.compile(r"^step-(\d+)\.json$", re.ASCII)


def check_replay_admissibility(
    regime: ProblemRegime,
    *,
    has_state_checkpoint: bool = True,
    effect_status: EffectReconciliationStatus = "local_only",
) -> ReplayAdmissibilityResult:
    """Determine whether one-step OPE and independent contextual replay are admissible.

    Parameters
    ----------
    regime : {'stateless_full_info', 'contextual_bandit', 'stateful_sequential'}
        Declared problem regime.
    has_state_checkpoint : bool, optional
        Whether a valid state checkpoint is present (default True).
    effect_status : str, optional
        Current external-effect reconciliation status (default ``'local_only'``).

    Returns
    -------
    ReplayAdmissibilityResult
        Explicit admissibility verdict rejecting stateful sequential regimes,
        missing checkpoints, or unreconciled external effects.

    Raises
    ------
    ValueError
        If ``effect_status`` is not a recognized ``EffectReconciliationStatus``.
    """
    if effect_status not in _VALID_EFFECT_STATUSES:
        raise ValueError(f"Unknown effect_status: {effect_status!r}")
    if not has_state_checkpoint:
        return ReplayAdmissibilityResult(
            schema_version=1,
            regime=regime,
            one_step_ope_supported=False,
            independent_counterfactual_supported=False,
            reason="missing_state_checkpoint",
            detail="Missing state checkpoint prevents deterministic continuation or replay.",
        )
    if effect_status in {"pending_reconciliation", "reconciliation_failed"}:
        return ReplayAdmissibilityResult(
            schema_version=1,
            regime=regime,
            one_step_ope_supported=False,
            independent_counterfactual_supported=False,
            reason="unreconciled_external_effect",
            detail="Unreconciled external side effects block counterfactual replay.",
        )
    if regime == "stateful_sequential":
        return ReplayAdmissibilityResult(
            schema_version=1,
            regime=regime,
            one_step_ope_supported=False,
            independent_counterfactual_supported=False,
            reason="action_dependent_state_transition",
            detail=(
                "Actions modify future state and reachable trajectories; one-step OPE and "
                "independent contextual counterfactual replay are unsupported."
            ),
        )
    return ReplayAdmissibilityResult(
        schema_version=1,
        regime=regime,
        one_step_ope_supported=True,
        independent_counterfactual_supported=True,
        reason=None,
        detail="Stateless or independent contextual regime admits one-step replay under its assumptions.",
    )


def _rng_at(seed: int, draws: int) -> random.Random:
    """Reconstruct owned deterministic RNG at exact ``(seed, draws)`` position."""
    rng = random.Random(seed)  # noqa: S311
    for _ in range(draws):
        rng.random()
    return rng


def _rng_digest(seed: int, draws: int) -> str:
    """Return deterministic SHA-256 digest representing owned RNG position."""
    return fingerprint({"rng_seed": seed, "rng_draws": draws})


def _resolve_intervention(
    proposed_action: Reference,
    constraint_override: tuple[Reference, str] | None,
) -> tuple[Reference, ActionIntervention]:
    """Validate proposed/override actions and build the ActionIntervention record."""
    if proposed_action not in _VALID_ACTIONS:
        raise ValueError(f"Unknown control action: {proposed_action.id}@{proposed_action.version}")
    if constraint_override is None:
        return proposed_action, ActionIntervention(
            proposed_action=proposed_action,
            executed_action=proposed_action,
            intervened=False,
            intervention_reason=None,
        )
    executed_action, reason = constraint_override
    if executed_action not in _VALID_ACTIONS:
        raise ValueError(f"Unknown override action: {executed_action.id}@{executed_action.version}")
    return executed_action, ActionIntervention(
        proposed_action=proposed_action,
        executed_action=executed_action,
        intervened=True,
        intervention_reason=reason,
    )


class InventoryControlEnv:
    """Deterministic finite-state controlled inventory environment with owned RNG.

    Parameters
    ----------
    config : InventoryEnvConfig
        Immutable inventory capacity, horizon, units and noise scale.
    owner : Reference
        Stable logical owner identity included in exported state bindings.
    seed : int, optional
        Initial seed for the owned deterministic RNG (default ``0``).

    Notes
    -----
    From ``inventory_level >= 2``, both ``preserve`` and ``consume_high`` yield
    identical instantaneous reward ``1.0`` (before optional owned-RNG noise),
    but ``consume_high`` depletes inventory by 2 (reaching terminal state ``0``
    from ``2``) while ``preserve`` retains inventory so future steps continue
    earning ``1.0``. Simulator mechanics verify control/accounting logic only
    and do not establish real-world causal validity.
    """

    def __init__(self, config: InventoryEnvConfig, *, owner: Reference, seed: int = 0) -> None:
        """Initialize the controlled environment at step 0 with owned RNG.

        Parameters
        ----------
        config : InventoryEnvConfig
            Validated environment configuration.
        owner : Reference
            Stable logical owner identity.
        seed : int, optional
            Non-negative deterministic RNG seed (default ``0``).
        """
        checked = InventoryEnvConfig.model_validate(config)
        self._binding = StateBinding(
            owner=Reference.model_validate(owner),
            implementation=CONTROL_IMPLEMENTATION,
            state_codec=CONTROL_CODEC,
            configuration_fingerprint=checked.fingerprint,
        )
        self._config = checked
        self._state = self._build_initial_state(seed)

    def _inv_spec(self) -> ScalarSpec:
        """Return inventory ScalarSpec."""
        return ScalarSpec(
            dimension=Reference(id="inventory", version="1"),
            semantics=self._config.inventory_unit,
            role="feature",
            minimum=0.0,
            maximum=float(self._config.max_inventory),
        )

    def _reward_spec(self) -> ScalarSpec:
        """Return reward ScalarSpec."""
        return ScalarSpec(
            dimension=Reference(id="instantaneous-reward", version="1"),
            semantics=self._config.reward_unit,
            role="objective",
        )

    def _cost_spec(self) -> ScalarSpec:
        """Return path-level cost ScalarSpec."""
        return ScalarSpec(
            dimension=Reference(id="step-cost", version="1"),
            semantics=self._config.cost_unit,
            role="objective",
            minimum=0.0,
        )

    def _make_obs(self, step: int, inventory_level: int) -> ControlObservation:
        """Construct immutable ControlObservation for ``(step, inventory_level)``."""
        inv_scalar = Scalar(spec=self._inv_spec(), value=float(inventory_level), status="observed")
        return ControlObservation(
            schema_version=1,
            step=step,
            state_id=f"inv-{inventory_level}",
            inventory=inv_scalar,
            state_fingerprint=fingerprint({"step": step, "inventory": inventory_level}),
            observed_at=_EPOCH + timedelta(minutes=step),
            source=self._config.source,
        )

    def _build_initial_state(self, seed: int) -> AlgorithmState[ControlAdapterState]:
        """Create fresh step-0 AlgorithmState for ``reset`` or ``__init__``."""
        if type(seed) is not int or seed < 0:  # pylint: disable=unidiomatic-typecheck
            raise ValueError("seed must be a non-negative integer")
        obs = self._make_obs(0, self._config.initial_inventory)
        payload = ControlAdapterState(
            schema_version=1,
            config=self._config,
            regime="stateful_sequential",
            step=0,
            inventory_level=self._config.initial_inventory,
            current_state=obs,
            cumulative_reward=0.0,
            cumulative_cost=0.0,
            terminated=False,
            truncated=False,
            rng_seed=seed,
            rng_draws=0,
            transitions=(),
        )
        return AlgorithmState[ControlAdapterState](schema_version=1, binding=self._binding, payload=payload)

    @property
    def config(self) -> InventoryEnvConfig:
        """Return immutable environment configuration.

        Returns
        -------
        InventoryEnvConfig
            Active environment configuration.
        """
        return self._config

    @property
    def binding(self) -> StateBinding:
        """Return exact state binding for checkpoint verification.

        Returns
        -------
        StateBinding
            Owner, implementation, codec and configuration fingerprint.
        """
        return self._binding

    @property
    def current_state(self) -> ControlObservation:
        """Return latest state observation.

        Returns
        -------
        ControlObservation
            Current step observation.
        """
        return self._state.payload.current_state

    def reset(self, *, seed: int = 0) -> ControlObservation:
        """Reset environment deterministically to step 0 with a fresh owned RNG seed.

        Parameters
        ----------
        seed : int, optional
            Non-negative deterministic RNG seed (default ``0``).

        Returns
        -------
        ControlObservation
            Initial step-0 observation.
        """
        self._state = self._build_initial_state(seed)
        return self._state.payload.current_state

    def step(
        self,
        proposed_action: Reference,
        *,
        constraint_override: tuple[Reference, str] | None = None,
        effect_status: EffectReconciliationStatus = "local_only",
    ) -> ControlTransition:
        """Advance one atomic environment transition with explicit intervention logging.

        Parameters
        ----------
        proposed_action : Reference
            Policy-proposed action (``preserve`` or ``consume_high``).
        constraint_override : tuple of (Reference, str) or None, optional
            Optional ``(executed_action, reason)`` safety/constraint override.
        effect_status : str, optional
            External-effect reconciliation status (default ``'local_only'``).

        Returns
        -------
        ControlTransition
            Complete transition record with separate ``terminated`` and
            ``truncated`` flags, instantaneous reward and path-level cost.

        Raises
        ------
        ValueError
            If the episode is already terminated/truncated or action is unknown.
        """
        prev = self._state.payload
        if prev.terminated or prev.truncated:
            raise ValueError("Cannot step a terminated or truncated episode; call reset() first")
        executed_action, intervention = _resolve_intervention(proposed_action, constraint_override)

        rng = _rng_at(prev.rng_seed, prev.rng_draws)
        noise = (rng.random() - 0.5) * 2.0 * self._config.noise_scale if self._config.noise_scale > 0.0 else 0.0
        new_draws = prev.rng_draws + (1 if self._config.noise_scale > 0.0 else 0)

        if executed_action == ACTION_PRESERVE:
            next_inv = prev.inventory_level
            base_reward = 1.0 if prev.inventory_level > 0 else 0.0
            step_cost_val = 0.1
        else:
            next_inv = max(0, prev.inventory_level - 2)
            base_reward = 1.0 if prev.inventory_level > 0 else 0.0
            step_cost_val = 0.25

        reward_val = base_reward + noise
        next_step = prev.step + 1
        terminated = next_inv == 0
        truncated = (not terminated) and (next_step >= self._config.horizon)
        after_obs = self._make_obs(next_step, next_inv)

        transition = ControlTransition(
            schema_version=1,
            step=prev.step,
            before_state=prev.current_state,
            action=intervention,
            after_state=after_obs,
            instantaneous_reward=Scalar(spec=self._reward_spec(), value=reward_val, status="observed"),
            step_cost=Scalar(spec=self._cost_spec(), value=step_cost_val, status="observed"),
            terminated=terminated,
            truncated=truncated,
            effect_status=effect_status,
            rng_state_digest=_rng_digest(prev.rng_seed, new_draws),
        )
        new_payload = ControlAdapterState(
            schema_version=1,
            config=self._config,
            regime=prev.regime,
            step=next_step,
            inventory_level=next_inv,
            current_state=after_obs,
            cumulative_reward=math.fsum((prev.cumulative_reward, reward_val)),
            cumulative_cost=math.fsum((prev.cumulative_cost, step_cost_val)),
            terminated=terminated,
            truncated=truncated,
            rng_seed=prev.rng_seed,
            rng_draws=new_draws,
            transitions=(*prev.transitions, transition),
        )
        self._state = AlgorithmState[ControlAdapterState](
            schema_version=1,
            binding=self._binding,
            payload=new_payload,
        )
        return transition

    def export_state(self) -> AlgorithmState[ControlAdapterState]:
        """Export complete immutable control adapter state for atomic persistence.

        Returns
        -------
        AlgorithmState of ControlAdapterState
            Revalidated state snapshot including owned RNG position.
        """
        return AlgorithmState[ControlAdapterState].model_validate(self._state)

    def restore_state(self, state: AlgorithmState[ControlAdapterState]) -> None:
        """Restore a compatible control adapter state, rejecting mismatches before assignment.

        Parameters
        ----------
        state : AlgorithmState of ControlAdapterState
            Previously exported state with exact matching binding and config.

        Raises
        ------
        ValueError
            If state binding or configuration differs from this environment.
        """
        checked = AlgorithmState[ControlAdapterState].model_validate(state)
        if checked.binding != self._binding or checked.payload.config.to_json() != self._config.to_json():
            raise ValueError("Control adapter state restore differs from exact owner binding or configuration")
        self._state = checked


_MAX_CHECKPOINT_BYTES = 16 * 1024 * 1024


def commit_state_atomically(
    directory: Path,
    generation: int,
    state: AlgorithmState[ControlAdapterState],
) -> Path:
    """Persist one control state generation immutably via unique staging and hard-link publish.

    Parameters
    ----------
    directory : pathlib.Path
        Target checkpoint directory.
    generation : int
        Positive monotonically increasing checkpoint generation.
    state : AlgorithmState of ControlAdapterState
        Immutable state snapshot to persist.

    Returns
    -------
    pathlib.Path
        Committed checkpoint path ``step-<generation>.json``.

    Raises
    ------
    ValueError
        If ``generation`` is not a positive integer or encoded state exceeds 16 MiB.
    FileExistsError
        If ``generation`` was already committed by another writer.
    """
    if type(generation) is not int or generation < 1:  # pylint: disable=unidiomatic-typecheck
        raise ValueError("Checkpoint generation must be a positive integer >= 1")
    encoded = state.to_json().encode("utf-8")
    if len(encoded) > _MAX_CHECKPOINT_BYTES:
        raise ValueError("Control checkpoint exceeds 16 MiB reader ceiling")
    directory.mkdir(parents=True, exist_ok=True)
    staged = directory / f".step-{generation:06d}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
    committed = directory / f"step-{generation:06d}.json"
    staged.write_bytes(encoded)
    try:
        os.link(staged, committed)
    finally:
        staged.unlink(missing_ok=True)
    return committed


def load_latest_committed_state(
    directory: Path,
    *,
    expected_binding: StateBinding,
) -> AlgorithmState[ControlAdapterState]:
    """Load the latest atomically committed checkpoint, ignoring unrenamed ``.tmp`` files.

    Parameters
    ----------
    directory : pathlib.Path
        Checkpoint directory containing ``step-*.json`` files.
    expected_binding : StateBinding
        Exact expected owner, implementation, codec and configuration binding.

    Returns
    -------
    AlgorithmState of ControlAdapterState
        Validated latest committed state.

    Raises
    ------
    ValueError
        If no committed checkpoint exists, file exceeds 16 MiB, or validation fails.
    """
    candidates: list[tuple[int, Path]] = []
    for path in directory.glob("step-*.json"):
        match = _CHECKPOINT_RE.fullmatch(path.name)
        if match is not None:
            candidates.append((int(match.group(1)), path))
    if not candidates:
        raise ValueError("No committed control checkpoint found")
    _, latest_path = max(candidates, key=lambda pair: pair[0])
    if latest_path.stat().st_size > _MAX_CHECKPOINT_BYTES:
        raise ValueError("Committed control checkpoint exceeds 16 MiB reader ceiling")
    return read_algorithm_state(
        latest_path.read_text(encoding="utf-8"),
        payload_type=ControlAdapterState,
        expected=expected_binding,
    )
