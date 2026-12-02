# Stateful control and external-effect adapter limits

When an action changes future inventory, cache contents, fuzzing corpus state,
or reachable observations, independent contextual replay is no longer valid.
`coleman.control` specifies an optional Gymnasium-comparable stateful control
adapter that marks this boundary explicitly instead of implying bandit
guarantees.

## Problem regimes and replay admissibility

`check_replay_admissibility` separates three problem regimes before any
counterfactual or off-policy evaluation runs:

| Regime | Action changes future state | One-step OPE | Independent counterfactual replay |
| --- | --- | --- | --- |
| `stateless_full_info` | No | Supported under regime assumptions | Supported under regime assumptions |
| `contextual_bandit` | No | Supported with valid propensities | Supported under regime assumptions |
| `stateful_sequential` | Yes | Rejected (`action_dependent_state_transition`) | Rejected (`action_dependent_state_transition`) |

Missing state checkpoints (`missing_state_checkpoint`) and unreconciled
external side effects (`unreconciled_external_effect`) reject replay in every
regime.

## Why identical instantaneous rewards diverge

`InventoryControlEnv` provides a finite-state controlled inventory environment
with two actions (`preserve` and `consume_high`), owned deterministic RNG, and
separate `terminated` and `truncated` flags matching the
[Gymnasium environment API](https://gymnasium.farama.org/api/env/):

- Starting from `inventory = 2` with `horizon = 2`, both `preserve` and
  `consume_high` return instantaneous reward `1.0` at step 0.
- `consume_high` depletes inventory from `2` to `0`, triggering
  `terminated = True` and yielding total return `1.0` (cost `0.25`).
- `preserve` keeps inventory at `2`, reaches step 2 with `truncated = True`,
  and yields total return `2.0` (cost `0.20`).

```mermaid
stateDiagram-v2
    [*] --> Inv2: reset(seed)
    Inv2 --> Inv2: preserve (r=1.0, cost=0.10)
    Inv2 --> Inv0: consume_high (r=1.0, cost=0.25)
    Inv0 --> [*]: terminated=True
    Inv2 --> [*]: step == horizon (truncated=True)
```

## Gymnasium comparison and scope limits

COLEMAN keeps `coleman.control` dependency-free (`pydantic` and stdlib only)
instead of bundling a reinforcement-learning stack:

- **Gymnasium alignment:** explicit `reset(seed=...)`, `step(...)`, separate
  `terminated` vs. `truncated` flags, and deterministic owned RNG state.
- **Added audit contracts:** `ActionIntervention` records proposed vs. executed
  actions and constraint override reasons; `ControlTransition` records
  instantaneous reward separately from path-level `step_cost`;
  `commit_state_atomically` and `load_latest_committed_state` persist
  checkpoints via `os.replace` while ignoring unrenamed `.tmp` crash files.
- **No RL framework by default:** PPO, GRPO, deep RL stacks, and hosted
  execution remain out of scope.

## Simulator mechanics vs. external side effects

- **Simulator provenance:** `TransitionSource = "modeled_simulator"` verifies
  state transitions, accounting, and crash recovery only. Simulator mechanics
  do not establish real-world causal validity.
- **No exactly-once physical execution:** local checkpointing cannot prove an
  external system executed an action exactly once. Live trading, cache
  mutation, or laboratory automation remains a host adapter responsibility with
  explicit `EffectReconciliationStatus` reconciliation.

## Primary references

- [Gymnasium environment API](https://gymnasium.farama.org/api/env/)
- Song et al., "Learning Relaxed Belady for Content Distribution Network
  Caching", USENIX NSDI 2020.
- Yue et al., "EcoFuzz: Adaptive Energy-Saving Greybox Fuzzing as a Variant of
  the Adversarial Multi-Armed Bandit", USENIX Security 2020.
- Cost-informed Bayesian reaction optimization, Digital Discovery 3:2289-2297,
  2024 (`10.1039/D4DD00225C`).
