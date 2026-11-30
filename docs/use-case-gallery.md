# Use-case gallery and research map

COLEMAN connects shipped CI test prioritization, cross-domain reference
workflows qualified in the unreleased v5 source, and a clearly bounded v5.x
research expansion map. Each row below separates **implemented and qualified
capabilities** from **planned research candidates** and links primary literature
without borrowing upstream accuracy or speedup claims as COLEMAN results.

## Shipped CI / TCPCI workflows

| Use case | Primary literature & venue | Runnable COLEMAN route | Status |
| --- | --- | --- | --- |
| Adaptive CI test-case prioritization (37 bandit policies, RNFail / TimeRank) | Prado Lima & Vergilio, *IEEE Transactions on Software Engineering* 48(2), 2022 ([DOI](https://doi.org/10.1109/TSE.2020.2992428)) | [First experiment](getting-started.md), [Policies and rewards](policies.md), `coleman.api.run` | **Shipped** (`[ci]`) |
| Highly configurable software prioritization (WTS / VTS) | Prado Lima et al., *SPLC* 2020 ([DOI](https://doi.org/10.1145/3382025.3414967)); *Empirical Software Engineering* 27, 2022 ([DOI](https://doi.org/10.1007/s10664-021-10093-3)) | [WTS / VTS guide](highly-configurable.md), [LibSSH ETL](hcs-parquet-etl.md) | **Shipped** (`[ci]`) |
| Historical CI corpora (LRTS Karaf/ActiveMQ/Log4j, RTPTorrent HikariCP, Westermo) | Mattis et al., *MSR* 2020; Cheng et al., *ISSTA* 2024; Strandberg, 2022 | [Datasets](datasets.md), [Source admission](corpus-admission.md) | **Shipped** (`[ci]`) |
| Controlled real-fault capture (Java JUnit, Python pytest, C Juliet) | Constructed paired fault-detection capture | [Controlled observations](controlled-faults.md) | **Shipped** (optional local runtimes) |
| Durable experiment planning, recovery and optional MCP | Point-in-time & protected evaluation contracts | [Durable experiments](durable-experiments.md), [Application API](application-api.md) | **Qualified in unreleased v5 source** (`[ci]`, `[mcp]`) |

## Cross-domain references qualified in unreleased v5 source

Six qualified cross-domain benchmark families execute in the base wheel through
`coleman.benchmarks.trajectory` (see [Cross-domain trajectory benchmarks](cross-domain-benchmarks.md)
and [Eight journeys](journeys.md)). All six are public synthetic or constructed
references; negative and inconclusive results remain valid outcomes.

| Family | Problem structure | Primary literature & venue | Runnable route | Status |
| --- | --- | --- | --- | --- |
| **Typed TCPCI ranking & prefix** | Ranking → budgeted serial-work prefix, partial feedback | Prado Lima & Vergilio, *IEEE TSE* 2022 | [TCPCI problem mapping](tcpci-problems.md), `coleman.problems.tcpci` | **Qualified in unreleased v5 source** (base wheel) |
| **Synthetic funded portfolio** | Causal clocks, expert/recipe mixture, constrained allocation, gross/net accounting | Freund & Schapire, *JCSS* 1997; Herbster & Warmuth, *ML* 1998 | [Synthetic portfolio](synthetic-portfolio.md), `examples/synthetic_portfolio/run.py` | **Qualified in unreleased v5 source** (base wheel) |
| **Resource / subset acquisition** | Finite budgeted subset selection and successive halving | Chen, Wang & Yuan, *ICML* 2013 | [Subset acquisition](subset-acquisition.md), `coleman.acquisition` | **Qualified in unreleased v5 source** (base wheel) |
| **Stationary UCB1** | Discrete chosen-only stochastic bandit | Auer, Cesa-Bianchi & Fischer, *Machine Learning* 47, 2002 | [Discrete feedback](discrete-feedback.md) | **Qualified in unreleased v5 source** (base wheel) |
| **Reversal Exp3** | Nonstochastic chosen-only adversarial bandit with regime reversal | Auer, Cesa-Bianchi, Freund & Schapire, *SIAM J. Comput.* 32(1), 2002 | [Discrete feedback](discrete-feedback.md) | **Qualified in unreleased v5 source** (base wheel) |
| **Fair i.i.d. negative control** | Uniform independent draws with zero predictable signal | Null-signal verification control (no adaptive win expected) | [Cross-domain benchmarks](cross-domain-benchmarks.md) | **Qualified in unreleased v5 source** (base wheel) |

## Planned v5.x research candidates (not shipped in 5.0)

The continuing v5.x research program evaluates **18 literature-motivated
application families** (`E01`–`E18`) plus **3 historical-series/finance tracks**
(`H01`–`H03`). None of these adapters is implemented in COLEMAN 5.0; each
requires its own source admission, capability-gap check and independent
qualification before shipping.

| Batch / Track | Candidate families | Status |
| --- | --- | --- |
| **First-four pilot candidates** | `E01` Time-series forecasting ensembles, `E02` Algorithm / solver selection, `E03` Multi-fidelity hyperparameter tuning, `E04` LLM / model routing under cost-quality budgets | **Planned / Unimplemented** (v5.x pilot gate) |
| **Operations & systems candidates** | `E05` Cloud / autoscaling resource allocation, `E06` Feature-flag & rollout gating, `E07` Caching / prefetching policy selection, `E08` Query-plan / index selection, `E09` Compiler / build-flag tuning, `E10` Alert / incident triage prioritization | **Planned / Unimplemented** (v5.x) |
| **Scientific & allocation candidates** | `E11` Active experimental design, `E12` Clinical / adaptive trial design (research simulation only), `E13` Dynamic pricing / inventory simulation, `E14` Ad / content slate recommendation, `E15` Energy / grid dispatch scheduling, `E16` Network routing & congestion control, `E17` Robotics / simulation parameter search, `E18` Fuzzing / security-testing seed scheduling | **Planned / Unimplemented** (v5.x) |
| **Historical series & finance tracks** | `H01` Public historical series ingestion, `H02` Historical own-book portfolio replay, `H03` Execution-aware intraday research adapter | **Planned / Unimplemented** (v5.x; research only, no live broker execution) |

See [Cross-domain trajectory benchmarks](cross-domain-benchmarks.md)
for the machine-readable ledger and explicit `required_for_v5_0 = False`
accounting.
