# Pooled, Separate, and Partially Pooled Task Learning

COLEMAN's hierarchical task-pooling module (`coleman.learning.pooling`) compares
three explicit parameter-sharing regimes across multiple bounded-loss expert
mixture tasks while keeping task preferences, outcome scales, and independent
evidence counts inspectable.

## Parameter-sharing regimes

For a fixed ordered set of experts $m \in \{1, \dots, K\}$, positive learning
rate $\eta > 0$, task-owned prior $\pi_t(m) > 0$, task cumulative loss
$L_t(m)$, and deduplicated shared mean loss $\bar{\ell}_{\text{shared}}(m)$:

| Mode | Effective score $S_t(m)$ | Effective shrinkage ratio | Causal provenance |
| --- | --- | --- | --- |
| `separate` ($\tau = 0$) | $L_t(m)$ | $0$ | Only `task`'s own `source_event` records |
| `pooled` | $L_{\text{shared}}(m)$ | $1$ | All deduplicated shared `source_event` records |
| `partially_pooled` ($\tau \ge 0$) | $L_t(m) + \tau\,\bar{\ell}_{\text{shared}}(m)$ | $\frac{\tau}{n_t + \tau}$ | All deduplicated shared `source_event` records |

Each task computes its simplex weights from its own prior $\pi_t$:

$$
w_t(m) = \frac{\pi_t(m)\exp\bigl(-\eta\,S_t(m)\bigr)}{\sum_{j=1}^{K}\pi_t(j)\exp\bigl(-\eta\,S_t(j)\bigr)}
$$

- When a held-out task starts with $n_t = 0$, partial pooling uses the shared
  mean loss ($\rho_t = 1$) without overwriting the task's own prior or
  preference identity.
- As task-specific observations grow ($n_t \to \infty$), $\rho_t = \tau / (n_t + \tau) \to 0$,
  limiting negative transfer when a task diverges from the pool.

## State ownership and causal flow

```mermaid
flowchart LR
    Obs["TaskObservation<br/>(task, source_event, dependency_group,<br/>outcome_semantics, horizon, preference)"] --> Gate["Scale / horizon /<br/>preference gate"]
    Gate --> TaskState["TaskSufficientStats<br/>(per-task L_t, counts, seen_events)"]
    Gate --> Dedup{"Unique source_event?"}
    Dedup -- "Yes" --> SharedState["SharedSufficientStats<br/>(deduplicated L_shared, events, groups)"]
    Dedup -- "No (repeated view)" --> CountOnly["Retain task update only;<br/>do not inflate independent count"]
    TaskState --> Decision["PoolingDecision<br/>(task weights + preference + provenance)"]
    SharedState --> Decision
```

## HCS organization vs. hierarchical evidence pooling

COLEMAN's HCS utilities (`coleman.application.hcs`) organize related software
configurations and shared tuning plans. Sharing a hyperparameter grid or rank
procedure across configurations is **not** hierarchical evidence pooling.
`coleman.learning.pooling` enforces three additional boundaries:

1. **No silent scale or horizon pooling:** `pooled` and `partially_pooled`
   reject tasks whose `outcome_semantics` or `horizon` differ from the declared
   shared comparability contract. `separate` mode remains supported for
   heterogeneous scales.
2. **Task preferences stay task-owned:** Each task keeps its own `preference`
   identifier and `InitialPrior`. Task-specific utility or holdings are never
   silently pooled.
3. **Repeated views are not independent evidence:** Multiple tasks observing the
   same `source_event` increment `total_observations` without inflating
   `independent_source_events` or `independent_dependency_groups`.

## Pre-outcome harm gate and conservative fallback

`evaluate_pooling_protocol` requires a pre-outcome `PoolingEvaluationProtocol`
fixing `training_tasks`, disjoint `held_out_tasks`, `training_cutoff`,
`candidate_shrinkages` (including `0.0`), `max_task_harm`, and
`min_independent_events`:

- `select_pooling_strength` fits $\tau$ strictly on `training_tasks` at or
  before `training_cutoff`. Held-out tasks and post-cutoff records never enter
  shrinkage selection.
- If worst per-task loss degradation relative to `separate` exceeds
  `max_task_harm`, or if `independent_source_events < min_independent_events`,
  the protocol rejects pooling and falls back conservatively to `separate`.
- Negative transfer and no-transfer outcomes are valid results; no universal
  positive-transfer guarantee is claimed.
