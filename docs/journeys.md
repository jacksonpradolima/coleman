# Eight input–cycle–output journeys

Each journey below traces a real installed COLEMAN component from **eligible
inputs at decision time** through **proposed and executed actions**, **eligible
feedback**, **state update** and **next decision** (or stateless result).
Displayed numbers are checked against the installed candidate and independent
arithmetic; toy examples demonstrate mechanics rather than empirical efficacy.

Optional durable-run identifiers, `RunSpec`, workspaces and transport envelopes
appear only in the workflow paths that require them.

## 1. Full-information learning (`Hedge`, `AnytimeHedge`, `FixedShare`)

**Install:** base wheel only (no `click`, `numpy`, `polars` or `duckdb`).
**Detailed guide:** [Combine CI experts](expert-mixtures.md) ·
[Standalone script](https://github.com/jacksonpradolima/coleman/blob/release/v5/examples/learning/references.py).

### Input table and field dictionary

| Panel | `expert-a` loss | `expert-b` loss | `expert-c` loss | Decision-time availability |
| ---: | ---: | ---: | ---: | --- |
| 1 | `0.0` | `1.0` | `1.0` | Observed after round 1 decision; unavailable before round 1 |
| 2 | `1.0` | `0.0` | `0.0` | Observed after round 2 decision; unavailable before round 2 |

| Field | Role | Type / shape | Units & bounds | Required / missingness | Clock / identity |
| --- | --- | --- | --- | --- | --- |
| `prior` | Initial mixture | `tuple[float, ...]` length 3 | Dimensionless `1`, `> 0`, sum `1` | Required; no nulls | Initial state before round 1 |
| `eta` / `anytime_multiplier` | Rate parameter | `float` | `> 0` (`ln(2)` for constant/FixedShare; `2.0` for anytime) | Profile-specific | Fixed in `ReferenceConfig` |
| `alpha` | Share parameter | `float` | `[0, 1)` (`0.1` for FixedShare) | FixedShare only | Fixed in `ReferenceConfig` |
| `FullPanel.rows` | Complete loss vector | 3 observed `OutcomeValue` rows | Dimensionless `1`, `[0, 1]`, role `loss` | All 3 required; `unknown`/`unavailable` rejected; `0.0` valid | Mature feedback after decision |

### Worked cycle (prior `(1/2, 1/4, 1/4)`)

Each method has its own update law: `AnytimeHedge` recomputes from cumulative
losses under a decreasing rate schedule (diverging from constant `Hedge` after
panel 1), while `FixedShare` redistributes mass after each update so symmetric
losses do not cancel back to the prior:

| Method & profile | Parameters | Weights after panel 1 `(0, 1, 1)` | Weights after panel 2 `(1, 0, 0)` | Notes |
| --- | --- | --- | --- | --- |
| `Hedge` (`hedge-constant`) | `eta = ln(2)` | `(2/3, 1/6, 1/6)` (`0.666667, 0.166667, 0.166667`) | `(1/2, 1/4, 1/4)` (`0.500000, 0.250000, 0.250000`) | Constant rate cancels symmetric losses `(1, 1, 1)` back to prior |
| `AnytimeHedge` (`hedge-anytime-cumulative`) | `anytime_multiplier = 2.0` | `(0.814920, 0.092540, 0.092540)` (`eta_next = 2*sqrt(ln(3)/2)`) | `(0.500000, 0.250000, 0.250000)` (`eta_next = 2*sqrt(ln(3)/3)`) | Recomputes from cumulative losses using `multiplier * sqrt(ln(K) / (updates + 1))` |
| `FixedShare` (`fixed-share-excluding-origin`) | `eta = ln(2)`, `alpha = 0.1` | `(37/60, 23/120, 23/120)` (`0.616667, 0.191667, 0.191667`) | `(178/415, 237/830, 237/830)` (`0.428916, 0.285542, 0.285542`) | Excluding-origin share prevents cancellation to prior |

**Limits:** Requires complete observed loss panels for all configured experts.
Weights are mixture coefficients, not calibrated probabilities.

---

## 2. Chosen-feedback MAB (`UCB1`, `Exp3`)

**Install:** base wheel only.
**Detailed guide:** [Learn from one CI recipe](discrete-feedback.md).

### Input table and field dictionary

| Round | Available arms | Proposed / executed arm | Sampling record | Observed reward (chosen arm only) | Unchosen arm outcomes |
| ---: | --- | --- | --- | ---: | --- |
| 1 | `arm-a`, `arm-b` | Chosen by learner (`UCB1` deterministic cold-start / `Exp3` sampled mass) | Exact mass (`Exp3`) or `not_required` (`UCB1`) | `0.0` (valid zero) or `1.0` | `not_applicable` / unobserved (never fabricated) |
| 2 | `arm-a`, `arm-b` | Updated arm selection using round-1 state | Logged per decision | Eligible reward for round-2 arm | `not_applicable` / unobserved |

| Field | Role | Type / shape | Units & bounds | Required / missingness | Clock / identity |
| --- | --- | --- | --- | --- | --- |
| `actions` | Discrete arm set | Non-empty `tuple[Reference, ...]` | Logical IDs | Required | Fixed at construction |
| `reward` | Chosen feedback | `OutcomeValue` (`[0, 1]`) | Dimensionless `1`, role `reward` | Chosen arm only; unchosen absent | Observed after execution |
| `SamplingRecord` | Selection provenance | `mechanism`, `probability` | `(0, 1]` for `Exp3` | Required for `Exp3`; `not_required` for `UCB1` | Recorded at decision time |
| Owned RNG state | Stochastic recovery | Typed non-executable buffer | Explicit generator state | Required for `Exp3` continuation | Exported/restored via state codec |

**Limits:** Unchosen arms never receive imputed losses. `UCB1` assumes bounded
stationary rewards; `Exp3` relies on its actual logged selection mass.

---

## 3. Solver-only (stateless finite coverage)

**Install:** base wheel only.
**Detailed guide:** [Finite coverage selection](finite-coverage.md) ·
[Standalone script](https://github.com/jacksonpradolima/coleman/blob/release/v5/examples/composition/solver_only.py).

### Input table and field dictionary

| Candidate | Modeled serial cost (`s`) | Covered outcomes | Outcome weights (`1`) | Budget (`s`) |
| --- | ---: | --- | --- | ---: |
| `A` | `2` | `x`, `y` | `x = 0.5`, `y = 0.3`, `z = 0.2` | `3` |
| `B` | `2` | `y`, `z` | (shared outcome table) | `3` |
| `C` | `1` | `z` | (shared outcome table) | `3` |

| Field | Role | Type / shape | Units & bounds | Required / missingness | Clock / identity |
| --- | --- | --- | --- | --- | --- |
| `candidates` | Indivisible choices | `tuple[CoverageCandidate, ...]` | Cost `Quantity` in `s`, `>= 0` | Required; finite Decimal | Snapshot at solve time |
| `outcomes` | Coverage targets | `tuple[CoverageOutcome, ...]` | Weight `Quantity` in `1`, `>= 0` | Required; finite Decimal | Snapshot at solve time |
| `constraints.budget` | Hard resource cap | `Quantity` (`3 s`) | Must match candidate cost unit (`s`) | Required | Checked before search |

### Worked solve (stateless — no learning update)

- **Feasible subsets within `3 s`:** `()` (`0 s`, `0.0`), `("C",)` (`1 s`, `0.2`),
  `("A",)` (`2 s`, `0.8`), `("B",)` (`2 s`, `0.5`), `("A", "C")` (`3 s`, `1.0`),
  `("B", "C")` (`3 s`, `0.5`).
- **Returned result (`branch_bound_v1`):** `status = "optimal"`, `selected_ids = ("A", "C")`,
  `cost = 3 s`, `objective = 1.0`.
- **State update:** **None.** A stateless solver returns feasibility, solution
  and certificate without inventing a learning loop.

---

## 4. Typed CI problem mapping (`coleman.problems.tcpci`)

**Install:** base wheel only.
**Detailed guide:** [Model a test-ranking decision](tcpci-problems.md) ·
[Standalone script](https://github.com/jacksonpradolima/coleman/blob/release/v5/examples/tcpci/ci.py).

### Input table and field dictionary

| Test case | Decision-time quoted duration (`s`) | Future verdict (held out at decision time) |
| --- | ---: | --- |
| `t1` | `2.0` | Observed only after execution |
| `t2` | `3.0` | Observed only after execution |
| `t3` | `4.0` | Observed only after execution |

| Field | Role | Type / shape | Units & bounds | Required / missingness | Clock / identity |
| --- | --- | --- | --- | --- | --- |
| `TestCase.duration_quote` | Decision-time cost quote | `Quantity` (`s`, `>= 0`) | Modeled serial seconds | Required; distinct from actual runtime | Available before ranking |
| `RankingAction` | Proposed complete order | Ordered tuple of test IDs | Permutation of available tests | Required | Proposed decision |
| `BudgetPrefix` / `SlateAction` | Executed affordable prefix | Ordered prefix within budget | Cumulative quoted `s <= budget` | Derived by `map_ranking` | Executed action; deferred tests stay unobserved |

**Worked cycle:** Given a `5.0 s` budget and proposed ranking `("t1", "t2", "t3")`,
`map_ranking` executes the affordable prefix `("t1", "t2")` (`5.0 s` modeled work)
and marks `"t3"` as deferred/unexecuted. Only executed tests produce observed
verdicts; deferred tests remain explicitly unobserved (`not_applicable`), never
coerced to passing (`0`).

---

## 5. Native TCPCI workflow (37 policies, WTS/VTS, sweeps)

**Install:** wheel + `[ci]` (add `[cli]` for `coleman` console commands).
**Detailed guide:** [First experiment](getting-started.md) · [Policies and rewards](policies.md).

| Build | `Name` | `Duration` (`s`) | `Verdict` (future label) | Native output fields |
| ---: | --- | ---: | ---: | --- |
| 1 | `unit`, `integration`, `system` | `1.0`, `2.0`, `4.0` | `0`, `1`, `0` | `fitness` = NAPFD (`[0, 1]`), `cost` = APFDc (`[0, 1]`), `prioritization_order` |
| 2 | `unit`, `integration`, `system` | `1.0`, `2.0`, `4.0` | `0`, `0`, `0` | Per-build Parquet row + updated agent state |
| 3 | `unit`, `integration`, `system` | `1.0`, `2.0`, `4.0` | `0`, `1`, `0` | Resumable checkpoint + provenance manifest |

**Important unit distinction:** In native TCPCI `NAPFDMetric`, `fitness` is
NAPFD and `cost` is APFDc — both are dimensionless, higher-is-better scores in
`[0, 1]`, not seconds or money. Sweeps, WTS/VTS configurable systems, Parquet/DuckDB/ClickHouse
storage and OpenTelemetry/Prometheus/Grafana live dashboards build directly on
this workflow.

---

## 6. Qualified synthetic funded portfolio

**Install:** base wheel (add `[cli]` to run `examples/synthetic_portfolio/run.py`).
**Detailed guide:** [Build a synthetic funded portfolio](synthetic-portfolio.md).

### Input table and field dictionary

| Field | Role | Type / shape | Units & bounds | Required / missingness | Clock / identity |
| --- | --- | --- | --- | --- | --- |
| `prices` | Decision-time valuation prices | Positive `Decimal` per asset | Currency / share (`> 0`) | Required; never future close | Decision clock `t` |
| `holdings` & `cash` | Pre-trade portfolio state | `Decimal` units & currency | Shares (`>= 0` long-only) & currency | Required; owned state | Carried from `t - 1` |
| `forecasts` / `recipes` | Caller-supplied signals or candidate recipes | Bounded floats / target vectors | Declared return/score units | Optional per route | Strictly `<= t` (causal) |
| `constraints` & `fee_rate` | Box/gross/turnover caps & fee schedule | Dimensionless fractions & currency | Non-negative finite bounds | Required | Declared in problem config |
| Realized return / price at `t + 1` | Future outcome | `Decimal` or `unavailable` | Currency / return | Held out at `t`; delayed/unavailable stays pending | Availability clock `t + 1` |

### Worked cycle and separation of quantities

1. **Eligible inputs at `t`:** current holdings, cash, decision-time prices and
   causal signals (`<= t`). Future prices at `t + 1` are strictly excluded.
2. **Proposed decision:** expert-mixture weights (over recipes/learners) are kept
   distinct from **target asset weights** (over securities).
3. **Constraint & execution step:** projection/solving enforces bounds and
   converts target holdings into **executed trades** and **executed holdings**
   with explicit **gross return**, **paid transaction charges** and **net equity**
   (separate from any solver L1 coefficient-movement penalty).
4. **Delayed or unavailable feedback:** when a period's realized outcome is not
   yet available (`pending` / `unavailable`), the learner does not update from
   fabricated zeros; once eligible feedback arrives, state updates and informs
   the `t + 1` proposal.

**What this capability cannot infer or solve:** It does not forecast live market
returns, connect to brokers, model intrabar order-book impact or guarantee
out-of-sample financial profit.

---

## 7. Resource and subset acquisition (`coleman.acquisition`)

**Install:** base wheel only.
**Detailed guide:** [Choose subsets and observations](subset-acquisition.md).

| Field | Role | Type / shape | Units & bounds | Required / missingness | Clock / identity |
| --- | --- | --- | --- | --- | --- |
| `candidates` | Finite acquisition arms/subsets | Typed candidate descriptors | Cost in declared resource unit | Required | Decision time |
| `budget` | Acquisition budget | `Quantity` (`> 0`) | Matching resource unit (e.g. `s` or trials) | Required | Enforced per round / horizon |
| `PurchasedResourceLedger` | Executed spend record | Immutable append-only entries | Exact spent vs remaining units | Updated per executed purchase | Replayable & resumable |

**Worked cycle:** The engine selects a feasible subset or successive-halving
allocation within the remaining budget, records purchased resources in the
ledger, accepts only eligible observed outcomes for purchased items (retaining
unpurchased items as unobserved) and updates surviving candidates for the next
acquisition round.

---

## 8. Online prediction and composed pipeline

**Install:** base wheel only.
**Detailed guide:** [Learn forecasts and allocate](continuous-decisions.md) ·
[Compare adaptive decisions](prequential-comparisons.md).

```mermaid
flowchart LR
    X[Eligible features x_t] --> R[AppendOnlyRidge forecast y_hat_t]
    R --> M[Optional expert / recipe mixture w_t]
    M --> O[Constrained continuous solver a_t]
    O --> E[Executed action & own-path accounting]
    E --> L[Eligible label y_t at availability clock]
    L --> R
```

| Stage | Input | Output | Can be omitted or user-owned? |
| --- | --- | --- | --- |
| **Forecasting (`AppendOnlyRidge`)** | Causal feature vector `x_t` | Point forecast `y_hat_t` + prediction error on eligible label `y_t` | Yes — pass caller-supplied forecasts directly |
| **Expert / recipe mixture (`Hedge` / `FixedShare`)** | Complete bounded loss panel over recipes | Expert weights `w_t` | Yes — skip when using a single solver or fixed recipe |
| **Constrained allocation (`coleman.optimization`)** | Objective, bounds, net/cash/gross limits | Feasible proposed allocation `a_t` + solver status | Yes — use any user-owned feasible mapper |
| **Executed accounting & matched ablations** | Executed action + eligible realized outcome | Gross/net performance vs matched static/equal-weight baselines | Optional — required only for comparative evaluation |

**Limits:** Prediction error (e.g. squared error), solver objective value,
coefficient movement penalty and executed net accounting are four separate
quantities and are never collapsed into a single score.
