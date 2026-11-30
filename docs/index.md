# Make adaptive decisions you can explain

**COLEMAN is a Python platform for modeling, executing, recovering and evaluating
adaptive decisions — with CI test-case prioritization (TCPCI) as its first-class
application and research lineage.**

Use a single base-wheel component (full-information expert mixtures, chosen-feedback
bandits, stateless finite/continuous solvers or online ridge prediction) without
constructing a CI runner, or run full TCPCI experiments across **37 native
policies**, RNFail/TimeRank rewards, WTS/VTS configurable systems, sweeps,
resumable checkpoints and protected comparisons.

Start with the short [COLEMAN in a nutshell](nutshell.md) overview, pick your
depth in [Install the components you need](core-installation.md), trace all
[eight input–cycle–output journeys](journeys.md), or run a complete local CI
experiment immediately.

[**COLEMAN in a nutshell →**](nutshell.md) · [**Run your first CI experiment →**](getting-started.md)

## Engineering you can inspect

The CI platform itself has a **configured 95% combined line/branch coverage gate**,
lock-wide dependency advisory audits, source and secret analysis, complexity and
maintainability limits, strict documentation builds and signed distributions with
a CycloneDX SBOM. The [quality and security guide](quality-and-security.md)
connects each commitment to its workflow, report and reproduction commands.

Use those engineering checks alongside the
[scientific evaluation protocol](evaluation-guide.md) when deciding how to adopt
the platform.

## Find your path

```mermaid
flowchart TD
    C[COLEMAN] --> N[COLEMAN in a nutshell]
    N --> K[Install components]
    N --> J[Eight journeys]
    N --> S[First CI experiment]
    J --> X[Model & decide]
    S --> X
    C --> D[Test histories]
    D --> X
    X --> E[Evaluation & benchmarks]
    E --> I[Integration & recovery]
    I --> W[Durable experiments & MCP]
    C --> G[Use-case gallery]
    C --> R[Research]
    click N "nutshell/" "COLEMAN in a nutshell"
    click K "core-installation/" "Install the components you need"
    click J "journeys/" "Eight input-cycle-output journeys"
    click S "getting-started/" "Run your first CI experiment"
    click D "datasets/" "Choose a source and workflow"
    click X "experiments/" "Configure experiments"
    click E "evaluation-guide/" "Evaluate evidence"
    click I "integration-guide/" "Explore integration"
    click W "durable-experiments/" "Plan, tune and recover an experiment"
    click G "use-case-gallery/" "Use-case gallery and research map"
    click R "research/" "Read the research"
```

The links below provide the same routes as the graph, including keyboard access.

| Your question | Start here | Continue with |
| --- | --- | --- |
| What does COLEMAN do in 2 minutes? | [COLEMAN in a nutshell](nutshell.md) | [Eight input–cycle–output journeys](journeys.md) |
| How do I use one learner or solver without a runner? | [Install the components you need](core-installation.md) | [Describe a decision](decision-contracts.md), [Objectives](objectives.md) |
| How do I run a first CI experiment? | [First experiment](getting-started.md) | [Core concepts](concepts.md), [Policies and rewards](policies.md) |
| How do I prepare a suite or history? | [Datasets and evidence types](datasets.md) | [Native input format](input-data.md) |
| How do I study configurable systems? | [WTS and VTS explained](highly-configurable.md) | [LibSSH source workflow](hcs-parquet-etl.md) |
| How do learning and funded allocation connect? | [Synthetic portfolio input → cycle → output](synthetic-portfolio.md) | [Expert mixtures](expert-mixtures.md), [Forecasting and continuous allocation](continuous-decisions.md) |
| Can I trust a comparison or cross-domain benchmark? | [Evaluation guide](evaluation-guide.md) | [Cross-domain trajectory benchmarks](cross-domain-benchmarks.md), [Protected evaluation](protected-evaluation.md) |
| What is shipped vs planned v5.x research? | [Use-case gallery](use-case-gallery.md) | [Research and citations](research.md), [Architecture](v5-architecture.md) |
| How do I migrate v4 experiments or CLI scripts? | [Moving existing experiments to v5](v5-compatibility.md) | [Integration guide](integration-guide.md), [API reference](api-reference.md) |

## What you can build with COLEMAN

| Your goal | Available workflow |
| --- | --- |
| Compare adaptive CI prioritization policies | The native TCPCI runner, [37 policies](policies.md), RNFail/TimeRank rewards, contextual inputs and [parameter sweeps](configuration.md) |
| Watch experiments while they run | [Provisioned Grafana dashboards](observability.md#watch-a-run): active executions, cycle progress, NAPFD/APFDc, checkpoint activity and ranking/evaluation latency |
| Understand the framework's resource footprint | [Persisted CPU and memory samples](observability.md#understand-resource-measurements), plus [Scalene and py-spy profiling](code-cost.md#2-runtime-cost) for investigating hotspots |
| Inspect feedback delays, queues and resource limits | [Typed lifecycle observations and operational measurements](operational-qualification.md), optional bounded OpenTelemetry gauges, cold/warm bootstrap and real durable-job workloads; requires the unreleased v5 source wheel |
| Query results with your analytical tools | [Parquet, embedded DuckDB or optional ClickHouse](observability.md#choose-result-storage), SQL and Polars analysis, with configuration and provenance retained locally |
| Stress a difficult CI decision | [32 deterministic interaction-covering cases](ci-stress-laboratory.md), explicit truth and feedback clocks, native Parquet and resumable agents |
| Manage changing CI recipes safely | [Versioned eligibility and explicit ownership](registry-lifecycle.md), prospective lifecycle, original feedback epochs and complete 32-child recovery; requires the unreleased v5 source wheel |
| Combine declared CI experts | [Full-information expert mixtures](expert-mixtures.md), three mathematical references and separately controlled coefficients, explicit cadence, bounds and a soft movement penalty; requires the unreleased v5 source wheel |
| Learn from the CI recipe you actually run | [Standalone chosen-feedback learners](discrete-feedback.md), sampled Exp3 with actual selection masses, stationary UCB1 and complete owned RNG/state continuation; requires the unreleased v5 source wheel |
| Learn forecasts and choose feasible allocations | [Independent online ridge and continuous optimization](continuous-decisions.md), eligible signed labels, coupled constraints and projected updates, with separate prediction errors and own-path charges; requires the unreleased v5 source wheel |
| Connect learning to a funded allocation path | [Synthetic portfolio experiment](synthetic-portfolio.md), exact modeled holdings/cash/drift and separate paths for actual learners, continuous solvers and simple baselines, with coefficient movement separate from paid charges; requires the unreleased v5 source wheel |
| Model test selection without a runner | [Independent TCPCI mapping](tcpci-problems.md), explicit duration quotes, exact modeled-work accounting and separate ranking/slate feedback; requires the unreleased v5 source wheel |
| Run an adaptive component as a durable job | [Typed task execution](typed-execution.md), approved concrete codecs, installed provider/dependency identity and complete-state recovery through the same coordinator as TCPCI; requires the unreleased v5 source wheel |
| Audit what a source actually supports | [Source admission](corpus-admission.md): original evidence, explicit units and a 35-axis production-reality matrix |
| Compare repeated CI experiments | [Raw build/seed records and paired repository-family means](corpus-evaluation.md), explicit missingness and protected access |
| Compare metrics with known limits | [Conservative bounded paired means](bounded-paired-evaluation.md), full-family uncertainty and practical equivalence under declared independent-unit assumptions |
| Assess public CI collection | [Bounded public Actions collection](public-ci-feasibility.md), typed receipts and reality-axis accounting that retains missing test and physical-cost evidence |
| Develop comparable baseline matrices | [Frozen native-policy and heuristic matrices](comparable-baselines.md), explicit incompatibilities, raw costs and checkpoint recovery |
| Evaluate configurable software | [Original LibSSH → WTS/VTS Parquet and checkpointed replay](hcs-parquet-etl.md), [CTest corroboration](hcs-trace-evidence.md) and [whole-set/variant strategies](highly-configurable.md) |
| Collect real-fault observations | [Controlled Java matrices](java-fault-matrix.md) and [Python source capture](python-source-capture.md), pinned source/runtime recipes, raw process evidence and offline recovery |
| Inspect a constructed C weakness | [Pinned Juliet/GCC capture](c-seeded-source-capture.md), an independent arithmetic oracle, raw process evidence and interruption recovery |
| Reproduce and inspect an experiment | [Typed RunSpec and the library API](api/experiment-api.md), [configuration identity and provenance](setup.md#identity-and-reproducibility), Parquet results and resumable checkpoints |
| Select finite coverage under a budget | [Coverage selection](finite-coverage.md), explicit costs and solver-specific certificates and limits |
| Choose a test subset or the next CI experiment | [Subset actions and bounded acquisition](subset-acquisition.md), existing coverage certificates, equal allocation or successive halving and resumable purchased-resource ledgers; requires the unreleased v5 source wheel |
| Allocate resources under declared scenarios | [Scenario-payoff allocation](scenario-payoffs.md), signed outcomes, resource constraints and conservative evidence handling |
| Check a CI decision before adoption | [Independent mathematical benchmarks](decision-benchmarks.md), [protected comparisons](protected-evaluation.md) and [operational accounting](operational-pilot.md) |
| Extend or integrate the platform | [Library API](api/experiment-api.md), [application API and optional MCP](application-api.md), [versioned domain results](domain-results.md), hooks and [runner extensions](extensibility.md) |
| Tune an experiment and return to it later | [Durable experiment workflows](durable-experiments.md): typed Random/UCB plans, bounded grids, native checkpoint recovery and audited evaluation; requires the unreleased v5 source wheel |

The workflows retain their own assumptions: a source conversion, controlled fault,
mathematical check and historical policy comparison answer different questions.
Follow the linked guide for a complete example and the evidence it supports.

## What a run gives you

A typed specification fixes the experiment configuration. The native runner
prioritizes tests, simulates the declared budget, updates learning state and
writes Parquet results. Resolved configuration and provenance accompany the
run; enabled checkpoints support continuation after interruption. You can query
results locally with DuckDB or Polars, or select an embedded DuckDB or shared
ClickHouse result sink. The optional [OpenTelemetry, Prometheus and Grafana
workflow](observability.md) connects live progress, ranking latency, CPU and memory
measurements to the experiment outputs.

[See the data flow and architecture](setup.md) · [Inspect a complete workflow](workflow.md)

## Research and evidence

The original studies connect the implemented workflows to their research questions:

- **Adaptive CI prioritization:** Prado Lima and Vergilio, [*A Multi-Armed Bandit Approach for Test Case Prioritization in Continuous Integration Environments*](https://doi.org/10.1109/TSE.2020.2992428), IEEE TSE, 2022.
- **Highly configurable software:** Prado Lima et al., [*Learning-based prioritization of test cases in continuous integration of highly-configurable software*](https://doi.org/10.1145/3382025.3414967), SPLC, 2020.
- **WTS/VTS evaluation:** the same authors, [*Cost-effective learning-based strategies for test case prioritization in continuous integration of highly-configurable software*](https://doi.org/10.1007/s10664-021-10093-3), Empirical Software Engineering, 2022.

The [research guide](research.md) connects those studies and the original algorithm,
dataset and statistical-method papers to the corresponding examples.

A successful data conversion or replay demonstrates that a workflow runs. A claim
about policy effectiveness also needs suitable source evidence, independent
observations and a protected comparison. The [evidence status](roadmap.md)
records what is available and what remains unverified, including the unfinished
historical cross-corpus confirmation.

## Build with us

[Contributing](contributing.md) covers development, documentation and review.
[Maintainability](maintainability.md) records the measured architectural and
docstring priorities. Compatibility history lives in the
[release archive](release-history.md), away from the learning path.
