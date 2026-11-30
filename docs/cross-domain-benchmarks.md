# Cross-domain trajectory benchmarks and negative controls

Verify that COLEMAN's v5 architecture works across distinct decision domains,
independent mathematical references and no-signal negative controls before
interpreting empirical results. The additive `coleman.benchmarks.trajectory`
package sits beside the unchanged version-1 finite
[decision benchmarks](decision-benchmarks.md) without altering existing v1
contracts, readers or golden fixtures.

## Status separation and scope

Every machine-readable `TrajectoryReport` separates four orthogonal statuses
instead of collapsing domains into one universal score:

| Field | Meaning |
| --- | --- |
| `mechanics` | Agreement between shipped production components and independent standard-library references |
| `compatibility` | Schema version checks, deterministic JSON round trips and legacy-reader preservation |
| `operational` | Real installed execution, explicit pre-checked work ceilings, checkpoint resume and idempotent publication |
| `empirical_efficacy` | Separate empirical-value disposition; synthetic replicates contribute zero empirical observation units |

Passing synthetic or replicate mechanics never establishes empirical superiority
or automatic production adoption. Negative and inconclusive outcomes are valid
and retained.

## Architecture and data flow

```mermaid
flowchart LR
    Manifest[TrajectoryManifest v1 + WorkBudget + 18-family ledger] --> Runner[run_trajectory_benchmarks]
    Runner --> TCPCI[Real TcpciProblem / map_ranking]
    Runner --> Portfolio[Real Book / execute + #368/#357/#365/#378 checks]
    Runner --> Acq[Real AllocationPlan / accept_receipt]
    Runner --> Bandits[Real DiscreteBandit: UCB1 & sampled Exp3]
    Runner --> Null[Fair-IID negative control]
    Oracles[Independent stdlib Fraction/KKT/PGF/Ridge oracles] --> Runner
    Runner --> Report[TrajectoryReport v1 + TrajectoryCheckpoint]
    Report --> Writer[Immutable ArtifactWriter JSON + Markdown]
```

## Complete input, cycle and output example

Run from a base installation with no optional scientific, CI or transport
packages required:

```python
from pathlib import Path

from coleman.artifacts import ArtifactWriter
from coleman.benchmarks.trajectory import (
    TrajectoryCheckpoint,
    TrajectoryReport,
    default_trajectory_manifest,
    publish_trajectory_report,
    run_trajectory_benchmarks,
)

manifest = default_trajectory_manifest()
# Run the first three families, persist a resumable checkpoint, then complete
partial = run_trajectory_benchmarks(manifest, max_new_families=3)
checkpoint = TrajectoryCheckpoint.from_json(partial.checkpoint().to_json())
report = run_trajectory_benchmarks(manifest, checkpoint=checkpoint)

assert report.status == "complete"
assert report.overall_statuses.mechanics == "passed"
assert report.overall_statuses.compatibility == "passed"
assert report.overall_statuses.operational == "passed"
assert report.overall_statuses.empirical_efficacy == "not_qualified"

artifact_path = publish_trajectory_report(report, ArtifactWriter(Path.cwd() / "artifacts"))
restored = TrajectoryReport.from_json(artifact_path.read_bytes())
assert restored.mathematical_identity == report.mathematical_identity
```

## Six required execution families

1. **TCPCI (`tcpci`)**: Executes real `TcpciProblem` and `map_ranking` with
   equal-duration ties, exact `10^-12` budget prefixes and missing-duration
   refusal.
2. **Synthetic portfolio (`synthetic_portfolio`)**: Executes real funded-book
   settlement (`execute`) on a cost-dominated reversal path and verifies five
   independent mathematical oracles:
   - `#368` exact rational L1 KKT active-cap/held-coordinate fixture and
     rejection of the invalid sequential soft-threshold-then-project shortcut;
   - `#368` `lambda=0` reduction to projection, whole-vector hold, nonunique
     KKT dual intervals and infeasible box rejection;
   - `#357` strictly past-only rolling sample volatility, clipping saturation
     and future-sample leakage refusal;
   - `#365` `AppendOnlyRidge` against an independent closed-form Gaussian
     elimination batch fit on identical eligible prefixes;
   - `#378` exact rational funded-book settlement confirming L1 objective
     penalties are never charged as executed fees.
3. **Resource/subset acquisition (`resource_acquisition`)**: Executes real
   `AllocationPlan`, `inspect_allocation` and `accept_receipt` with shared
   once-per-run setup charges, delayed receipts, duplicate-receipt idempotency
   and full JSON checkpoint round trips after every purchase.
4. **Stationary chosen-only UCB1 (`stationary_ucb1`)**: Executes real
   `DiscreteBandit` (`ucb1-binary64-v1`) against `fixed_arm_a` and `uniform`
   across 20 synthetic model-replicate worlds by 32 rounds (1,920 chosen
   outcomes, 640 learner updates, 1,280 source draws), keeping expected best
   fixed arm (`24`) separate from expected realized hindsight maximum.
5. **Reversal sampled Exp3 (`reversal_exp3`)**: Executes real `DiscreteBandit`
   (`exp3-dyadic53-v1`) on a 32-round symmetric reversal (`3/4 -> 1/4` vs
   `1/4 -> 3/4`) across 20 worlds by 32 rounds. Exact PGF/CDF arithmetic keeps
   `max E[fixed-arm reward] = 16` distinct from
   `E[max realized fixed-arm reward] = 17.372932088919317...`. Candidate
   identities are case-qualified (`stationary-ucb1::*` and `reversal-exp3::*`),
   with `empirical_observation_units = 0`.
6. **Fair independent-draw negative control (`fair_iid_negative_control`)**:
   Demonstrates why adaptive learning has no predictive edge on fair IID
   lottery-style draws.

## Fair independent-draw negative control

For `N` equally likely independent symbols and `k` distinct tickets purchased
before a draw, conditional hit probability is exactly `k / N`. In the bundled
4-symbol, 3-round joint-null reference, policy A always chooses symbol `0`,
while policy B chooses symbol `1` initially and the previous draw thereafter
(strictly eligible past). Each buys one ticket per round at `1/4` credit with
a `1` credit hit payout and no prize-pool splitting.

Exact enumeration across all `4^3 = 64` paths yields `D = successes(A) - successes(B)`
with mean `0` and exact joint variance `5/4`, whereas an invalid
independent-binomial difference test would report variance `9/8`:

| `D` | `-3` | `-2` | `-1` | `0` | `1` | `2` | `3` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Exact probability | `1/64` | `6/64` | `13/64` | `19/64` | `22/64` | `3/64` | `0` |

Expected gross payout is `3/4`, expected paid ticket cost is `3/4` and expected
net outcome is `0`. Finite-sample lucky wins are explicitly retained in
`simulated_lucky_win_worlds`; the negative control never requires every seed to
lose and sets `predictive_edge_claimed = false`.

## Continuing 18-family v5.x expansion ledger

`default_expansion_ledger()` retains an exact 18-family snapshot tracked under
issue `#382` (with first-four review gate `#387` and separate historical
finance tasks `#402`, `#403`, `#404`):

- **Batch 1 — Initial pilots (4 families)**: `E01` (`#383` Forecast combination),
  `E02` (`#384` ASlib solver selection), `E03` (`#385` HPOBench budgeted
  tuning), `E04` (`#386` RouterBench model routing).
- **Batches 2–4 — Subsequent families (14 families)**: `E05`–`E18` (`#388`–`#401`).

All 18 expansion families remain `planned` (`required_for_v5_0 = false`,
`qualification_status = "unqualified"`, `empirical_efficacy_status = "not_qualified"`).
Source identification never counts as a shipped adapter, and upstream literature
tables are never COLEMAN efficacy claims.

## Primary references

- Auer, Cesa-Bianchi and Fischer (2002), *Finite-time Analysis of the Multiarmed Bandit Problem*, Machine Learning 47(2–3), 235–256.
- Auer, Cesa-Bianchi, Freund and Schapire (2002), *The Nonstochastic Multiarmed Bandit Problem*, SIAM Journal on Computing 32(1), 48–77.
- Freund and Schapire (1997), *A Decision-Theoretic Generalization of On-Line Learning and an Application to Boosting*, JCSS 55(1), 119–139.
- Boyd et al. (2017), *Multi-Period Trading via Convex Optimization*, Foundations and Trends in Optimization 3(1), 1–76.
