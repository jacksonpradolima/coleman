# Stateful control and external-effect adapter limits

When an action changes future inventory, cache contents, fuzzing corpus state,
or reachable observations, independent contextual replay is no longer valid.
`coleman.control` defines an optional Gymnasium-comparable stateful control
adapter that makes this boundary explicit.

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

`InventoryControlEnv` models a finite-state controlled inventory problem with
two actions (`preserve` and `consume_high`), owned deterministic RNG, and
separate `terminated` and `truncated` flags matching the
[Gymnasium environment API](https://gymnasium.farama.org/api/env/).

Starting from `inventory = 2` with `horizon = 2`, both `preserve` and
`consume_high` return instantaneous reward `1.0` at step 0. `consume_high`
depletes inventory from `2` to `0`, sets `terminated = True`, and ends with
total return `1.0` and cost `0.25`. `preserve` keeps inventory at `2`, reaches
step 2 with `truncated = True`, and ends with total return `2.0` and cost
`0.20`.

```mermaid
stateDiagram-v2
    [*] --> Inv2: reset(seed)
    Inv2 --> Inv2: preserve (r=1.0, cost=0.10)
    Inv2 --> Inv0: consume_high (r=1.0, cost=0.25)
    Inv0 --> [*]: terminated=True
    Inv2 --> [*]: step == horizon (truncated=True)
```

## Gymnasium comparison and scope limits

`coleman.control` depends only on `pydantic` and the Python standard library.
It matches Gymnasium's explicit `reset(seed=...)`, `step(...)`, separate
`terminated` and `truncated` flags, and deterministic owned RNG state.

On top of that interface, `ActionIntervention` logs proposed vs. executed
actions and constraint override reasons, and `ControlTransition` records
instantaneous reward separately from path-level `step_cost`.
`commit_state_atomically` writes each checkpoint to a unique staging file and
publishes it immutably with `os.link` (refusing to overwrite existing
generations), while `load_latest_committed_state` selects the highest integer
generation and ignores unrenamed `.tmp` crash artifacts. PPO, GRPO, deep RL
stacks, and hosted execution remain out of scope.

## Simulator mechanics vs. external side effects

`InventoryEnvConfig` restricts `source` to `"modeled_simulator"` so local
synthetic runs cannot be serialized as external observations. Simulator
mechanics test transitions, accounting, and crash recovery only; they do not
establish real-world causal validity.

Local checkpointing cannot prove an external system executed an action exactly
once. Live trading, cache mutation, and laboratory automation remain host
adapter responsibilities with explicit `EffectReconciliationStatus`
reconciliation.

## Primary references

- [Gymnasium environment API](https://gymnasium.farama.org/api/env/)
- Song et al., "Learning Relaxed Belady for Content Distribution Network
  Caching", USENIX NSDI 2020.
- Yue et al., "EcoFuzz: Adaptive Energy-Saving Greybox Fuzzing as a Variant of
  the Adversarial Multi-Armed Bandit", USENIX Security 2020.
- Cost-informed Bayesian reaction optimization, Digital Discovery 3:2289-2297,
  2024 (`10.1039/D4DD00225C`).
