"""Versioned contracts for stateful control and external-effect adapter limits (#371).

Distinguishes stateless/full-information, contextual bandit, and stateful
sequential regimes, separates terminated from truncated episodes, retains
proposed vs executed actions and path-level costs, and marks external-effect
reconciliation explicitly without claiming exactly-once physical execution.
"""

from __future__ import annotations

import math
from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from coleman.core.base import CoreContract, CoreImmutable
from coleman.core.identity import Reference
from coleman.core.numeric import Binary64, Scalar
from coleman.core.primitives import Fingerprint, Identifier
from coleman.core.temporal import Timestamp
from coleman.core.units import UnitSemantics

ProblemRegime = Literal["stateless_full_info", "contextual_bandit", "stateful_sequential"]
TransitionSource = Literal["modeled_simulator", "observed_external"]
EffectReconciliationStatus = Literal[
    "local_only",
    "pending_reconciliation",
    "reconciled",
    "reconciliation_failed",
]
UnsupportedReplayReason = Literal[
    "action_dependent_state_transition",
    "missing_state_checkpoint",
    "unreconciled_external_effect",
]

MAX_STEPS = 4096
StepCount = Annotated[int, Field(strict=True, ge=0, le=MAX_STEPS)]


class ControlObservation(CoreContract):
    """Immutable observed state at one control step with explicit units and source.

    Attributes
    ----------
    step : int
        Non-negative episode step index.
    state_id : str
        Canonical discrete or structured state label.
    inventory : Scalar
        Observed finite state quantity with explicit units and bounds.
    state_fingerprint : str
        Deterministic SHA-256 fingerprint of the full environment state.
    observed_at : Timestamp
        Explicit timezone-aware observation timestamp.
    source : {'modeled_simulator', 'observed_external'}
        Distinguishes simulator mechanics from real external observations.
    """

    step: StepCount
    state_id: Identifier
    inventory: Scalar
    state_fingerprint: Fingerprint
    observed_at: Timestamp
    source: TransitionSource

    @model_validator(mode="after")
    def _validate_observed_inventory(self) -> Self:
        """Require observed finite inventory scalar (reject missing state)."""
        if self.inventory.status != "observed" or self.inventory.value is None:
            raise ValueError("ControlObservation requires an observed finite inventory state")
        return self


class ActionIntervention(CoreImmutable):
    """Retain proposed versus executed action and any constraint intervention.

    Attributes
    ----------
    proposed_action : Reference
        Action proposed by the policy before environment or safety constraints.
    executed_action : Reference
        Action actually applied after any intervention.
    intervened : bool
        True if a safety or feasibility constraint overrode the proposal.
    intervention_reason : str or None
        Required explanation when ``intervened`` is True; ``None`` otherwise.
    """

    proposed_action: Reference
    executed_action: Reference
    intervened: Annotated[bool, Field(strict=True)]
    intervention_reason: Annotated[str, Field(strict=True, min_length=1, max_length=256)] | None

    @model_validator(mode="after")
    def _validate_intervention(self) -> Self:
        """Keep intervention flag, reason and action equality coherent."""
        if self.intervened and self.intervention_reason is None:
            raise ValueError("ActionIntervention requires an intervention_reason when intervened=True")
        if not self.intervened and self.intervention_reason is not None:
            raise ValueError("Non-intervened ActionIntervention must have intervention_reason=None")
        if not self.intervened and self.proposed_action != self.executed_action:
            raise ValueError("Non-intervened ActionIntervention must have proposed_action == executed_action")
        return self


class ControlTransition(CoreContract):
    """One atomic step transition with separate termination, truncation and cost records.

    Attributes
    ----------
    step : int
        Step index at which this transition was applied.
    before_state, after_state : ControlObservation
        Exact pre-step and post-step state observations.
    action : ActionIntervention
        Proposed vs executed action and intervention record.
    instantaneous_reward : Scalar
        Observed instantaneous step reward (distinct from future trajectory value).
    step_cost : Scalar
        Observed non-negative path-level step cost.
    terminated : bool
        True when the task reached a natural terminal condition (for example,
        inventory exhaustion).
    truncated : bool
        True when the episode stopped due to an external horizon or time cap.
    effect_status : str
        External-effect reconciliation status (never implies exactly-once
        physical execution from local checkpointing alone).
    rng_state_digest : str
        SHA-256 digest of the owned environment RNG state after the step.
    """

    step: StepCount
    before_state: ControlObservation
    action: ActionIntervention
    after_state: ControlObservation
    instantaneous_reward: Scalar
    step_cost: Scalar
    terminated: Annotated[bool, Field(strict=True)]
    truncated: Annotated[bool, Field(strict=True)]
    effect_status: EffectReconciliationStatus
    rng_state_digest: Fingerprint

    @model_validator(mode="after")
    def _validate_transition(self) -> Self:
        """Enforce step chronology and observed finite reward/cost scalars."""
        if self.step != self.before_state.step:
            raise ValueError("ControlTransition step must equal before_state.step")
        if self.after_state.step != self.before_state.step + 1:
            raise ValueError("ControlTransition after_state.step must equal before_state.step + 1")
        if self.instantaneous_reward.status != "observed" or self.instantaneous_reward.value is None:
            raise ValueError("ControlTransition requires an observed finite instantaneous_reward")
        if self.step_cost.status != "observed" or self.step_cost.value is None or self.step_cost.value < 0.0:
            raise ValueError("ControlTransition requires an observed non-negative step_cost")
        return self


class InventoryEnvConfig(CoreContract):
    """Configuration for the finite-state controlled inventory reference environment.

    Attributes
    ----------
    reference : Reference
        Stable versioned environment specification identifier.
    initial_inventory : int
        Starting discrete inventory level (must be ``>= 1`` and ``<= max_inventory``).
    max_inventory : int
        Maximum discrete inventory capacity.
    horizon : int
        Maximum step count before ``truncated=True``.
    inventory_unit : UnitSemantics
        Exact unit semantics for inventory counts.
    reward_unit : UnitSemantics
        Exact unit semantics for instantaneous reward.
    cost_unit : UnitSemantics
        Exact unit semantics for path-level action cost.
    noise_scale : float
        Non-negative bounded stochastic perturbation applied via owned RNG.
    source : {'modeled_simulator', 'observed_external'}
        Declared transition provenance (defaults to ``'modeled_simulator'``).
    """

    reference: Reference
    initial_inventory: Annotated[int, Field(strict=True, ge=1, le=100)] = 2
    max_inventory: Annotated[int, Field(strict=True, ge=1, le=100)] = 4
    horizon: Annotated[int, Field(strict=True, ge=1, le=MAX_STEPS)] = 4
    inventory_unit: UnitSemantics = Field(
        default_factory=lambda: UnitSemantics(unit="1", meaning="discrete-inventory-units-v1")
    )
    reward_unit: UnitSemantics = Field(
        default_factory=lambda: UnitSemantics(unit="1", meaning="step-utility-reward-v1")
    )
    cost_unit: UnitSemantics = Field(
        default_factory=lambda: UnitSemantics(unit="1", meaning="step-operational-cost-v1")
    )
    noise_scale: Annotated[Binary64, Field(ge=0.0, le=1.0)] = 0.0
    source: Literal["modeled_simulator"] = "modeled_simulator"

    @model_validator(mode="after")
    def _validate_bounds(self) -> Self:
        """Require initial_inventory <= max_inventory."""
        if self.initial_inventory > self.max_inventory:
            raise ValueError("initial_inventory cannot exceed max_inventory")
        return self


def _validate_step0_state(state: ControlAdapterState) -> None:
    """Verify step-0 inventory and zero cumulative totals."""
    if state.inventory_level != state.config.initial_inventory:
        raise ValueError("Step-0 ControlAdapterState inventory_level must equal initial_inventory")
    if not math.isclose(state.cumulative_reward, 0.0, abs_tol=1e-12) or not math.isclose(
        state.cumulative_cost, 0.0, abs_tol=1e-12
    ):
        raise ValueError("Step-0 ControlAdapterState cumulative totals must be 0.0")


def _validate_transition_links(transitions: tuple[ControlTransition, ...]) -> None:
    """Verify contiguous step indices, state linkage, and no post-terminal continuation."""
    for idx, trans in enumerate(transitions):
        if trans.before_state.step != idx:
            raise ValueError("Transition history steps must be contiguous from 0")
        if idx == 0:
            continue
        prev = transitions[idx - 1]
        if prev.terminated or prev.truncated:
            raise ValueError("Transition history cannot continue after a terminated or truncated step")
        if trans.before_state != prev.after_state:
            raise ValueError("Transition history before_state must equal previous after_state")


def _validate_transition_chain(state: ControlAdapterState) -> None:
    """Verify initial state, transition continuity, totals and terminal/horizon flags."""
    if not state.transitions:
        _validate_step0_state(state)
        return
    first = state.transitions[0]
    if first.before_state.step != 0 or first.before_state.inventory.value != float(state.config.initial_inventory):
        raise ValueError("First transition must start at step 0 with config.initial_inventory")
    _validate_transition_links(state.transitions)
    if state.transitions[-1].after_state != state.current_state:
        raise ValueError("Final transition after_state must equal current_state")

    exp_reward = math.fsum(float(t.instantaneous_reward.value or 0.0) for t in state.transitions)
    exp_cost = math.fsum(float(t.step_cost.value or 0.0) for t in state.transitions)
    if not math.isclose(state.cumulative_reward, exp_reward, rel_tol=1e-11, abs_tol=1e-12):
        raise ValueError("ControlAdapterState cumulative_reward differs from transition sum")
    if not math.isclose(state.cumulative_cost, exp_cost, rel_tol=1e-11, abs_tol=1e-12):
        raise ValueError("ControlAdapterState cumulative_cost differs from transition sum")


class ControlAdapterState(CoreContract):
    """Complete serializable state for deterministic restart and owned-RNG replay.

    Attributes
    ----------
    config : InventoryEnvConfig
        Fixed immutable environment configuration.
    regime : {'stateless_full_info', 'contextual_bandit', 'stateful_sequential'}
        Declared problem regime.
    step : int
        Current episode step count.
    inventory_level : int
        Current discrete inventory state.
    current_state : ControlObservation
        Latest observed state.
    cumulative_reward : float
        Accumulated instantaneous reward along the realized trajectory.
    cumulative_cost : float
        Accumulated path-level step cost along the realized trajectory.
    terminated : bool
        True if episode ended via terminal state.
    truncated : bool
        True if episode ended via horizon truncation.
    rng_seed : int
        Initial seed of the owned deterministic RNG.
    rng_draws : int
        Number of RNG draws already consumed (for exact deterministic replay).
    transitions : tuple of ControlTransition
        Complete ordered transition history.
    """

    config: InventoryEnvConfig
    regime: ProblemRegime
    step: StepCount
    inventory_level: Annotated[int, Field(strict=True, ge=0, le=100)]
    current_state: ControlObservation
    cumulative_reward: Binary64
    cumulative_cost: Binary64
    terminated: Annotated[bool, Field(strict=True)]
    truncated: Annotated[bool, Field(strict=True)]
    rng_seed: Annotated[int, Field(strict=True, ge=0)]
    rng_draws: Annotated[int, Field(strict=True, ge=0)]
    transitions: Annotated[tuple[ControlTransition, ...], Field(max_length=MAX_STEPS)]

    @model_validator(mode="after")
    def _validate_state_invariants(self) -> Self:
        """Keep persisted control state cross-field invariants, RNG draws and history coherent."""
        if self.regime != "stateful_sequential":
            raise ValueError("ControlAdapterState requires regime='stateful_sequential'")
        if self.inventory_level > self.config.max_inventory:
            raise ValueError("ControlAdapterState inventory_level cannot exceed config.max_inventory")
        if self.step > self.config.horizon:
            raise ValueError("ControlAdapterState step cannot exceed config.horizon")
        if self.cumulative_cost < 0.0:
            raise ValueError("ControlAdapterState cumulative_cost must be non-negative")
        if self.current_state.step != self.step or len(self.transitions) != self.step:
            raise ValueError("ControlAdapterState step, current_state.step and len(transitions) must agree")
        if self.current_state.inventory.value != float(self.inventory_level):
            raise ValueError("ControlAdapterState current_state.inventory must match inventory_level")
        expected_draws = self.step if self.config.noise_scale > 0.0 else 0
        if self.rng_draws != expected_draws:
            raise ValueError("ControlAdapterState rng_draws must match step when noise_scale > 0 else 0")
        expected_terminated = self.inventory_level == 0
        expected_truncated = (not expected_terminated) and (self.step >= self.config.horizon)
        if self.terminated != expected_terminated or self.truncated != expected_truncated:
            raise ValueError("ControlAdapterState terminated/truncated flags contradict inventory and horizon")
        _validate_transition_chain(self)
        return self


class ReplayAdmissibilityResult(CoreContract):
    """Explicit admissibility verdict for one-step OPE and independent counterfactual replay.

    Attributes
    ----------
    regime : {'stateless_full_info', 'contextual_bandit', 'stateful_sequential'}
        Evaluated problem regime.
    one_step_ope_supported : bool
        Whether one-step off-policy evaluation is structurally admissible.
    independent_counterfactual_supported : bool
        Whether independent contextual counterfactual replay is admissible.
    reason : str or None
        Explicit refusal code when unsupported.
    detail : str
        Bounded human explanation of the boundary.
    """

    regime: ProblemRegime
    one_step_ope_supported: Annotated[bool, Field(strict=True)]
    independent_counterfactual_supported: Annotated[bool, Field(strict=True)]
    reason: UnsupportedReplayReason | None
    detail: Annotated[str, Field(strict=True, min_length=1, max_length=512)]
