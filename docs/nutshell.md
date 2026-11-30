# COLEMAN in a nutshell

COLEMAN is a Python platform for **modeling, executing, recovering and evaluating
adaptive decisions**, with **CI test-case prioritization (TCPCI)** as its
first-class application and research lineage.

Every workflow answers four explicit questions:

1. **What the caller supplies:** typed eligible inputs, available actions, units,
   bounds and (when applicable) decision/event/availability clocks.
2. **Which decision a capability makes:** a ranking, discrete choice, finite
   subset, expert-mixture weight vector or constrained continuous allocation.
3. **What it returns:** a typed proposal, an executed action (when constraints or
   budgets alter the proposal), explicit feasibility/status and optional evidence.
4. **How feedback changes the next decision:** eligible observed outcomes update
   learner-owned state (weights, counts, ridge statistics or RNG buffers) without
   leaking future labels; stateless solvers return a checked solution without
   inventing a learning update.

```mermaid
flowchart LR
    I[Eligible inputs & clocks] --> D[Capability: learner, MAB, solver or problem]
    D --> P[Proposed decision]
    P --> E[Constraint / budget execution]
    E --> F[Eligible feedback at maturity / receipt]
    F --> U[State update or stateless result]
    U --> N[Next decision & inspectable evidence]
```

## Choose your depth

You do not need `RunSpec`, workspaces, durable jobs, CLI commands or MCP tools
to call a single learner or solver. Install only the profile your code uses:

| Depth | Minimal install | Direct route | Outer layers optional? |
| --- | --- | --- | --- |
| **Learning only** | Base wheel (`pydantic`, `packaging` only) | `coleman.learning.reference` (`Hedge`, `AnytimeHedge`, `FixedShare`) or `coleman.learning.controlled` | Yes — no runner, workspace, Click or DuckDB |
| **MAB only** | Base wheel | `coleman.bandits` (`UCB1`, `Exp3`) with learner-owned RNG and chosen-only feedback | Yes — no runner or full-information panel |
| **Solver only** | Base wheel | `coleman.selection.solve_coverage`, `coleman.allocation.select_allocation`, `coleman.optimization` | Yes — stateless; no learner state or loop |
| **Custom problem adapter** | Base wheel | `coleman.core`, `coleman.objectives`, `coleman.problems.tcpci`, `coleman.acquisition` | Yes — compose with your own data or host loop |
| **CLI commands** | Wheel + `[cli]` (`click==8.1.8`) | `coleman`, `coleman-task`, `coleman-mcp`, `coleman-task-mcp`, `python -m coleman.benchmarks` | Yes — Click is lazily imported only by CLIs |
| **Complete CI experiments** | Wheel + `[ci]` (or `[ci,cli]`) | `coleman.api.run`, 37 native policies, WTS/VTS, Parquet/DuckDB, sweeps, checkpoints | Add `[analytics]`, `[mcp]`, `[telemetry]`, `[clickhouse]` only when needed |

See [Install the components you need](core-installation.md) for the exact extras
matrix, verified wheel commands and the optional isolated-runtime interchange route.

## Start from a worked trace

Every supported capability has a complete worked **input → decision → execution →
eligible feedback → next decision** trace with field dictionaries, units and
independently verified arithmetic:

- **[Eight input–cycle–output journeys](journeys.md)** — full-information
  learning (`Hedge`, `AnytimeHedge`, `FixedShare`), chosen-feedback MAB (`UCB1`,
  `Exp3`), stateless solver-only, typed CI mapping, native TCPCI, synthetic
  portfolio, resource acquisition and composed online prediction.
- **[First CI experiment](getting-started.md)** — end-to-end native TCPCI run
  with Random and UCB, Parquet output and checkpoint continuation.
- **[Synthetic funded portfolio](synthetic-portfolio.md)** — complete prices,
  causal clocks, holdings/cash/drift and gross/net accounting.
- **[Use-case gallery](use-case-gallery.md)** — shipped workflows, qualified
  v5.0 cross-domain benchmarks and clearly labeled planned v5.x research tracks.

## Domain-fit checklist

Check your problem against these seven criteria before installing optional
runtime layers or choosing an adaptive method:

| Criterion | Question to answer | If unmet or unknown |
| --- | --- | --- |
| **Action kind** | Is the action a ranking, single choice, finite subset, simplex mixture or constrained continuous vector? | Use an explicit typed space; do not relabel a ranking as a single-arm bandit. |
| **Feedback visibility** | Do you observe every expert's loss (`full_panel`) or only the executed action (`chosen`)? | Never fabricate unchosen losses from chosen-only feedback. |
| **Feedback timing** | Are outcomes immediate, delayed by a known maturity/receipt clock, or sometimes unavailable? | Keep pending/unknown/unavailable outcomes explicit; do not coerce missingness to zero. |
| **Objective & units** | Are raw outcomes, physical resource costs, bounded losses and user preferences distinct? | Declare explicit `UnitSemantics` and transforms; keep fees separate from movement penalties. |
| **Constraints & execution** | Can budgets, boxes or trading limits alter the proposed action? | Record proposed versus executed actions separately. |
| **State & effects** | Does the decision mutate external state or require durable retry/recovery? | Use direct owned state for pure math; add `TaskService`/`WorkflowService` only for durable local execution. |
| **Missing capability / signal** | Could adaptation fail to beat a simple baseline or lack sufficient evidence? | Prefer explicit `unsupported`, `infeasible`, `insufficient_evidence` or `retain_baseline` outcomes. |

## Current support boundaries

| Capability | Status in integration source (`4.20.0`, unreleased v5) | Key assumptions and limits |
| --- | --- | --- |
| Native TCPCI runner (37 policies, RNFail/TimeRank, WTS/VTS, sweeps) | **Implemented** (`[ci]`) | Modeled serial simulation; historical effectiveness requires protected corpus evidence. |
| Full-information expert mixtures (`Hedge`, `AnytimeHedge`, `FixedShare`, controlled) | **Implemented** (base wheel) | Requires complete observed bounded loss vectors; coefficients are not calibrated probabilities. |
| Chosen-feedback MAB (`UCB1`, `Exp3`) | **Implemented** (base wheel) | Chosen-only feedback with owned RNG state; no unobserved counterfactuals. |
| Finite & continuous solvers (`selection`, `allocation`, `optimization`) | **Implemented** (base wheel) | Stateless bounded solves; optimality holds only within declared solver/numerical limits. |
| Online ridge prediction (`AppendOnlyRidge`) & synthetic portfolio adapter | **Implemented** (base wheel) | Public synthetic research reference; no live broker execution or return guarantee. |
| Resource / subset acquisition (`acquisition`) | **Implemented** (base wheel) | Finite budgeted subset/halving acquisition; purchased-resource accounting is explicit. |
| Cross-domain trajectory benchmarks & fair i.i.d. negative control | **Implemented** (base wheel) | Six real-component families; negative/inconclusive results are valid outcomes. |
| Optional lazy Click CLI (`[cli]`) & MCP stdio (`[mcp]`) | **Implemented** (optional extras) | Base wheel stays Click-free and MCP-free; CLI commands require `[cli]`. |
| Continuing v5.x literature families (`E01`–`E18`) and historical finance (`H01`–`H03`) | **Planned / Unimplemented** | Evidence-gated v5.x research program; not shipped in 5.0. |
| Live broker orders, calibrated probability claims from toy scores, Python < 3.14 SDK | **Unsupported** | Explicitly out of scope; isolated-runtime JSON interchange is separate from SDK support. |
