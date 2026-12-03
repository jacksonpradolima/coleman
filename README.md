# COLEMAN

**Adaptive decisions with inspectable evidence: from standalone learners, solvers, and off-policy evaluators to 37 CI test-prioritization policies, reproducible experiments, and protected comparisons.**

[![Documentation](https://img.shields.io/badge/docs-start_here-4051b5)](https://jacksonpradolima.github.io/coleman/)
[![Python](https://img.shields.io/badge/python-3.14%2B-blue)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

[![Tests](https://github.com/jacksonpradolima/coleman/actions/workflows/codecov.yml/badge.svg?branch=main&event=push)](https://github.com/jacksonpradolima/coleman/actions/workflows/codecov.yml?query=branch%3Amain)
[![Configured coverage gate: 95%](https://img.shields.io/badge/coverage_gate-95%25-brightgreen)](docs/quality-and-security.md#tests-and-coverage)
[![Sonar vulnerabilities](https://sonarcloud.io/api/project_badges/measure?project=jacksonpradolima_coleman4hcs&metric=vulnerabilities)](https://sonarcloud.io/summary/overall?id=jacksonpradolima_coleman4hcs)
[![Sonar security rating](https://sonarcloud.io/api/project_badges/measure?project=jacksonpradolima_coleman4hcs&metric=security_rating)](https://sonarcloud.io/summary/overall?id=jacksonpradolima_coleman4hcs)

[![Dependency advisory audit](https://github.com/jacksonpradolima/coleman/actions/workflows/security-audit.yml/badge.svg?branch=main)](https://github.com/jacksonpradolima/coleman/actions/workflows/security-audit.yml)
[![Lint and NumPy parameter documentation](https://github.com/jacksonpradolima/coleman/actions/workflows/pylint.yml/badge.svg?event=pull_request)](https://github.com/jacksonpradolima/coleman/actions/workflows/pylint.yml?query=event%3Apull_request)
[![Complexity and maintainability](https://github.com/jacksonpradolima/coleman/actions/workflows/code-cost.yml/badge.svg?event=pull_request)](https://github.com/jacksonpradolima/coleman/actions/workflows/code-cost.yml?query=event%3Apull_request)
[![Documentation build](https://github.com/jacksonpradolima/coleman/actions/workflows/docs.yml/badge.svg?branch=main&event=push)](https://github.com/jacksonpradolima/coleman/actions/workflows/docs.yml?query=branch%3Amain)

> **Release status:** COLEMAN 5.0.0 is published on `main`. See the [5.0.0 release notes](docs/releases/5.0.0.md) for the capability matrix and migration guide from 4.20.0.

COLEMAN connects **eligible inputs -> proposed and executed decisions -> causal feedback -> inspectable evidence**. Start with a single component from the 2-dependency base wheel (full-information expert mixtures, chosen-feedback bandits, finite or continuous solvers, online ridge forecasting, preference models, task pooling, stateful control checks, or off-policy evaluators), or run complete CI/TCPCI experiments across [37 native policies](#mab-policies-available), `RNFail` and `TimeRank` rewards, WTS/VTS configurable systems, [parameter sweeps](#sweep-engine), resumable checkpoints, and [protected comparisons](docs/protected-evaluation.md).

COLEMAN builds on the [original TCPCI study](https://doi.org/10.1109/TSE.2020.2992428) (**IEEE Transactions on Software Engineering, TSE**), the [SPLC configurable-software study](https://doi.org/10.1145/3382025.3414967), and its [Empirical Software Engineering extension](https://doi.org/10.1007/s10664-021-10093-3). **TCPCI remains its flagship application.**

**Choose only the runtime dependencies you need:** install the base wheel (`pydantic` and `packaging` only) for standalone learners, solvers, and evaluators; add `[cli]` for 21 lazy Click commands, `[ci]` for native TCPCI/Parquet/DuckDB workflows, `[analytics]` for SciPy statistical comparisons, `[mcp]` for stdio MCP tools, or `[telemetry]` / `[clickhouse]` for live observability. Read [component installation](docs/core-installation.md) for full details.

[COLEMAN in a nutshell](docs/nutshell.md) · [Eight journeys](docs/journeys.md) · [Use-case gallery](docs/use-case-gallery.md) · [Run your first experiment](#quick-start) · [Explore the policies](#mab-policies-available) · [Choose a dataset](#datasets) · [Read the research](#research-background) · [Inspect quality and security](#quality-you-can-inspect) · [Contribute](CONTRIBUTING.md)

## Quality you can inspect

Research software needs inspectable engineering evidence. COLEMAN enforces a **configured 95% combined line and branch coverage gate**, bounds complexity and maintainability, audits every locked dependency, and publishes **Sigstore-signed distributions with a CycloneDX SBOM**. Follow each check to inspect its scope and results:

| Engineering commitment | Verification and evidence |
| --- | --- |
| Test behavior and recovery | [Python 3.14 test suite](https://github.com/jacksonpradolima/coleman/actions/workflows/codecov.yml): unit and integration tests, versioned golden fixtures, deterministic identities, interrupted writes, checkpoint continuation, and import boundaries; a failed coverage gate fails the run |
| Audit known dependency vulnerabilities | [Lock-wide advisory audit](https://github.com/jacksonpradolima/coleman/actions/workflows/security-audit.yml): runtime, optional, and development packages across platforms on dependency changes, weekly, and on demand; queried pins and JSON results stay retained |
| Review dependency changes | [License and vulnerability review](https://github.com/jacksonpradolima/coleman/actions/workflows/dependency-review.yml) on pull requests, alongside Dependabot updates and [security reporting](SECURITY.md) |
| Inspect source and credentials | [SonarCloud analysis](https://sonarcloud.io/summary/overall?id=jacksonpradolima_coleman4hcs) and GitGuardian PR checks |
| Keep code and API documentation consistent | [Ruff lint/format and NumPy parameter checks](https://github.com/jacksonpradolima/coleman/actions/workflows/pylint.yml) at documented public entry points |
| Bound structural complexity | [Xenon and Radon gates](https://github.com/jacksonpradolima/coleman/actions/workflows/code-cost.yml): block/module/average limits C/B/A and maintainability index >= 20 |
| Keep human and machine documentation usable | [Strict documentation builds](https://github.com/jacksonpradolima/coleman/actions/workflows/docs.yml) and [deterministic `llms.txt` verification](https://github.com/jacksonpradolima/coleman/actions/workflows/llms-txt.yml) |
| Measure the installed implementation | [Decision observations](https://github.com/jacksonpradolima/coleman/actions/workflows/decision-benchmarks.yml): bounded correctness and performance profiles from an installed wheel outside the checkout |
| Make releases inspectable | [Published wheel, sdist, Sigstore bundles, and SBOM](https://github.com/jacksonpradolima/coleman/releases/latest), produced with locked tooling by the [release workflow](https://github.com/jacksonpradolima/coleman/actions/workflows/release.yml) |

The [quality and security guide](docs/quality-and-security.md) explains how to read the badges, reproduce checks, and verify release artifacts. The coverage badge states the enforced threshold; measured coverage appears in the test log. Local qualification also verifies static typing, docstring coverage, and installed-package examples. Engineering checks complement the [scientific comparison protocol](docs/evaluation-guide.md).

## One platform, connected workflows

```mermaid
flowchart TD
    C[COLEMAN: adaptive CI test prioritization]
    C --> D[Prepare test histories]
    C --> E[Run budgeted experiments]
    C --> V[Evaluate the evidence]
    C --> O[Study CI integration]
    D --> E
    E --> V
    V --> O
    R[Research and explicit assumptions] --> D
    R --> V
```

## What you can build with COLEMAN

| Your goal | Available workflow |
| --- | --- |
| Compare adaptive CI prioritization policies | Native TCPCI runner, [37 policies](#mab-policies-available), `RNFail`/`TimeRank` rewards, contextual inputs, and [parameter sweeps](#sweep-engine) |
| Watch experiments while they run | [Provisioned Grafana dashboards](docs/observability.md#watch-a-run): active executions, cycle progress, NAPFD/APFDc, checkpoint activity, and ranking/evaluation latency |
| Understand the framework's resource footprint | [Persisted CPU and memory samples](docs/observability.md#understand-resource-measurements) plus [Scalene and py-spy profiling](docs/code-cost.md) |
| Inspect feedback delays, queues, and resource limits | [Typed operational observations](docs/operational-qualification.md), optional bounded OpenTelemetry gauges, cold/warm bootstrap measurements, and durable-job workloads |
| Query results with your analytical tools | [Parquet, embedded DuckDB, or optional ClickHouse](#results-and-live-observability), SQL, and Polars analysis with local configuration and provenance |
| Stress a difficult CI decision | [32 deterministic interaction-covering cases](docs/ci-stress-laboratory.md), explicit truth and feedback clocks, native Parquet, and resumable agents |
| Replay late CI outcomes | [Typed delayed-feedback replay](docs/causal-replay.md), explicit maturity and receipt timestamps, immutable live decisions, and pending feedback |
| Resume independent adaptive recipes | [Owned state and complete checkpoints](docs/state-recovery.md): explicit RNG buffers, pending labels, predictor/cache state, applied/virtual paths, and local acknowledgments |
| Manage changing CI recipes safely | [Versioned eligibility and explicit ownership](docs/registry-lifecycle.md): prospective lifecycle, original feedback epochs, and checked declared roots across 32-child checkpoints |
| Combine declared CI experts | [Full-information expert mixtures](docs/expert-mixtures.md): `Hedge`, `AnytimeHedge`, and `FixedShare`, plus controlled coefficients with target sharing, hard bounds, release cadence, and L1 movement penalties |
| Learn from the CI recipe you actually run | [Standalone chosen-feedback learners](docs/discrete-feedback.md): sampled Exp3 with finite-grid selection mass, stationary UCB1, and complete owned RNG/state continuation |
| Condition decisions on chronological context | [Context-conditioned learning](docs/context-conditioned-learning.md): point-in-time feature contracts separating full-information conditional ridge from selected-action IPS contextual bandits |
| Share evidence across related tasks | [Hierarchical task pooling](docs/hierarchical-pooling.md): explicit `separate`, `pooled`, and `partially_pooled` expert mixtures with per-task priors and deduplicated shared evidence |
| Infer pairwise preferences and multiobjective targets | [Preference learning and multiobjective support](docs/preference-learning.md): L2-regularized Bradley-Terry pairwise inference and Wierzbicki reference-point search |
| Check stateful control and replay limits | [Stateful control and adapter limits](docs/stateful-control.md): Gymnasium-comparable adapter that refuses one-step OPE and independent replay when actions alter future state or leave unreconciled external effects |
| Audit off-policy estimators before promotion | [Off-policy evaluation](docs/off-policy-evaluation.md): `ipw`, `snips`, `dr`, and `dm` with Kish ESS diagnostics, clipping/propensity bias bounds, fixed-sample Wald and Maurer-Pontil empirical Bernstein intervals, normal-mixture martingale confidence sequences, and first-class `unsupported` outcomes |
| Learn forecasts and choose feasible allocations | [Independent online ridge and continuous optimization](docs/continuous-decisions.md): eligible signed labels, coupled quadratic solves, projected online updates, and explicit net/cash/gross limits |
| Connect learning to a funded allocation path | [Synthetic portfolio experiment](docs/synthetic-portfolio.md): expert learners, ridge, and constrained solvers composed with exact modeled holdings, cash, drift, and own-path charges |
| Model test selection without a runner | [Independent TCPCI problem mapping](docs/tcpci-problems.md): explicit duration quotes, exact modeled-work prefix, selected feedback, and direct Hedge/coverage compositions |
| Run an adaptive component as a durable job | [Typed task execution](docs/typed-execution.md): approved concrete codecs, installed provider/dependency identity, and complete-state recovery through library, CLI, and optional MCP interfaces |
| Compare a complete adaptive decision procedure | [Causal comparisons and conservative fallback](docs/prequential-comparisons.md): separate prediction, coefficients, feasible execution, and own-path charges while preserving insufficient evidence |
| Freeze an experiment before inspecting results | [Domain-neutral evaluation protocol](docs/evaluation-protocol.md): declared candidate laws, explicit quantities, raw seed panels, and independent-unit means |
| Audit what a source actually supports | [Source admission](docs/corpus-admission.md): original evidence, explicit units, and a 35-axis production-reality matrix |
| Compare repeated CI experiments | [Raw build/seed records and paired repository-family means](docs/corpus-evaluation.md), explicit missingness, and protected access |
| Compare metrics with known limits | [Conservative bounded paired means](docs/bounded-paired-evaluation.md), full-family uncertainty, and practical equivalence under declared independent-unit assumptions |
| Assess public CI collection | [Bounded public Actions collection](docs/public-ci-feasibility.md), typed receipts, and reality-axis accounting |
| Develop comparable baseline matrices | [Frozen native-policy and heuristic matrices](docs/comparable-baselines.md), explicit incompatibilities, raw costs, and checkpoint recovery |
| Evaluate configurable software | [Original LibSSH -> WTS/VTS Parquet and checkpointed replay](docs/hcs-parquet-etl.md), [CTest corroboration](docs/hcs-trace-evidence.md), and [whole-set/variant strategies](docs/highly-configurable.md) |
| Collect real-fault observations | [Controlled Java matrices](docs/java-fault-matrix.md) and [Python source capture](docs/python-source-capture.md), pinned source/runtime recipes, raw process evidence, and offline recovery |
| Inspect a constructed C weakness | [Pinned Juliet/GCC capture](docs/c-seeded-source-capture.md), an independent arithmetic oracle, raw process evidence, and interruption recovery |
| Reproduce and inspect an experiment | [Typed `RunSpec` and the library API](#library-api), [configuration identity and provenance](#provenance), Parquet results, and resumable checkpoints |
| Select finite coverage under a budget | [Coverage selection](docs/finite-coverage.md), explicit costs, and solver-specific certificates and limits |
| Choose a test subset or the next CI experiment | [Subset actions and bounded acquisition](docs/subset-acquisition.md): retained coverage certificates, equal allocation or successive halving, purchased-only observations, and resumable resource accounting |
| Allocate resources under declared scenarios | [Scenario-payoff allocation](docs/scenario-payoffs.md), signed outcomes, resource constraints, and conservative evidence handling |
| Check a CI decision before adoption | [Independent mathematical benchmarks](docs/decision-benchmarks.md), [protected comparisons](docs/protected-evaluation.md), and [operational accounting](docs/operational-pilot.md) |
| Extend or integrate the platform | [Library API](#library-api), [application API and optional MCP](docs/application-api.md), [versioned domain results](docs/domain-results.md), hooks, and [runner extensions](docs/extensibility.md) |
| Tune an experiment and return to it later | [Durable experiment workflows](docs/durable-experiments.md): typed Random/UCB plans, bounded grids, native checkpoint recovery, and a separate audited evaluation stage |

Each workflow keeps its own assumptions: a source conversion, controlled fault, mathematical check, and historical policy comparison answer different questions. Follow the linked guide for a complete example and its supported evidence.

## MAB policies available

**37 native configuration names** cover simple comparators, confidence bounds, Bayesian scores, changing histories, contextual features, and portfolio-style ranking recipes. These names identify families; they do not certify sampled-action or feedback guarantees:

| Family | Available policies |
| --- | --- |
| Random and greedy | `Random`, `Greedy`, `EpsilonGreedy`, `DecayEpsilonGreedy`, `OptimisticGreedy`, `EpsilonDecreasing` |
| Confidence-based exploration | `UCB`, `UCB1`, `UCB2`, `KLUCB`, `UCBTuned`, `UCBV`, `MOSSUCB` |
| Bayesian and stochastic exploration | `ThompsonSampling`, `BayesianUCB`, `BootstrappedThompson`, `Softmax`, `Pursuit`, `PHE` |
| Adversarial exploration | `EXP3`, `EXP3IX` |
| Changing histories and recent feedback | `SlidingWindowUCB`, `DiscountedUCB`, `ChangeDetectionUCB`, `FRRMAB`, `SlMAB` |
| Contextual | `LinUCB`, `SWLinUCB`, `LinTS`, `SWLinTS`, `ContextualEpsilonGreedy`, `SWContextualEpsilonGreedy` |
| Combinatorial | `CombinatorialUCB`, `CombinatorialThompson` |
| Dueling and ranking | `DuelingUCB`, `PairwiseThompsonRanking` |
| Portfolio meta-policy | `PortfolioUCB` |

Use the [policy guide](docs/policies.md) to compare families, rewards, parameters, and contextual features. The [native behavior audit](docs/native-policy-semantics.md) documents what all 37 recipes consume and emit, their factory and window restrictions, and how to retain versioned pre-evaluation rankings without treating scores as probabilities. Three legacy factory routes require explicit window-agent construction; the audit preserves those limits alongside the 34 factory recipes. See the [constructor reference](docs/api/policy.md) for the exact API and the [baseline workflow](docs/comparable-baselines.md) for history-based heuristic comparators.

The original [bandit analysis](https://doi.org/10.1023/A:1013689704352), [LinUCB study](https://arxiv.org/abs/1003.0146), and [combinatorial framework](https://proceedings.mlr.press/v28/chen13a.html) provide the theoretical foundations. A policy name alone does not establish that a CI adaptation satisfies a theorem's assumptions or outperforms simple comparators.

## Choose your path

| Start with a question | Follow this path |
| --- | --- |
| How does the feedback loop work? | [Concepts](docs/concepts.md) -> [policies and rewards](docs/policies.md) -> [first experiment](docs/getting-started.md) |
| Can I use my CI history? | [Input format](docs/input-data.md) -> [dataset workflows](docs/datasets.md) -> [source qualification](docs/corpus-admission.md) |
| How do I compare methods fairly? | [Evaluation guide](docs/evaluation-guide.md) -> [comparable baselines](docs/comparable-baselines.md) -> [protected comparisons](docs/protected-evaluation.md) |
| What about configurations and variants? | [WTS and VTS](docs/highly-configurable.md) -> [original LibSSH workflow](docs/hcs-parquet-etl.md) -> [CTest evidence](docs/hcs-trace-evidence.md) |
| How would this fit into CI? | [Integration guide](docs/integration-guide.md) -> [operational pilot](docs/operational-pilot.md) -> [shadow evaluation](docs/prospective-shadow.md) |
| How do I see progress and resource usage? | [Results and monitoring](#results-and-live-observability) -> [live dashboard setup](docs/observability.md) -> [runtime profiling](docs/code-cost.md) |

## Quick start

Use **Python 3.14 or newer** in a virtual environment. Pin the signed 5.0.0 wheel and verify its SHA-256 before installation, or install optional extras as needed:

```bash
# Verified base wheel (pydantic + packaging only)
python -m pip install "https://github.com/jacksonpradolima/coleman/releases/download/v5.0.0/coleman-5.0.0-py3-none-any.whl#sha256=08ba80105c4e26bcff6aa43e6527b45544615aff574c6e0c5f1e9ff250f56fdd"

# Add optional extras from the same pinned GitHub Release wheel (bare PyPI `coleman` belongs to another project)
python -m pip install "coleman[ci,cli] @ https://github.com/jacksonpradolima/coleman/releases/download/v5.0.0/coleman-5.0.0-py3-none-any.whl#sha256=08ba80105c4e26bcff6aa43e6527b45544615aff574c6e0c5f1e9ff250f56fdd"
```

Follow [component installation](docs/core-installation.md) for all extras (`[cli]`, `[ci]`, `[analytics]`, `[mcp]`, `[telemetry]`, `[clickhouse]`) and standalone usage examples.

### Library API

Save the following as `first_run.py` in an empty directory (requires `coleman[ci]`). It creates a small authored history, runs `Random` and `UCB`, and prints the result directory. Durations are in seconds (`s`).

```python
from pathlib import Path

import polars as pl

from coleman.api import run
from coleman.spec import RunSpec

dataset = Path("data/example-ci")
dataset.mkdir(parents=True, exist_ok=True)
rows = [
    {"BuildId": build, "Name": name, "Duration": duration,
     "CalcPrio": 0, "LastRun": "2026-01-01", "Verdict": verdict}
    for build in (1, 2, 3)
    for name, duration, verdict in (
        ("unit", 1.0, 0), ("integration", 2.0, build % 2), ("system", 4.0, 0)
    )
]
pl.DataFrame(rows).write_parquet(dataset / "features-engineered.parquet")

spec = RunSpec.model_validate({
    "execution": {"independent_executions": 1, "parallel_pool_size": 1, "seed": 42},
    "experiment": {
        "datasets_dir": "data", "datasets": ["example-ci"],
        "policies": ["Random", "UCB"], "rewards": ["RNFail"],
        "budget": {"mode": "ratio", "values": [0.5]},
    },
    "algorithm": {"ucb": {"rnfail": {"c": 1.0}}},
    "results": {"out_dir": "runs"},
    "checkpoint": {"enabled": True, "interval": 1},
})
result = run(spec)
print(result.run_id, result.artifacts_dir)
```

```bash
python first_run.py
```

The [complete tutorial](docs/getting-started.md) explains the output, queries it with DuckDB, enables checkpoint continuation, and runs the same experiment from YAML. The [configuration reference](docs/configuration.md) covers packs and sweeps.

## Sweep engine

Compare `UCB` exploration settings without writing another execution loop. Reuse `spec` from the example above and append this code to `first_run.py`:

```python
from coleman.api import run_many, sweep
from coleman.spec.sweep import SweepAxis, SweepSpec

base = spec.model_copy(deep=True)
base.experiment.policies = ["UCB"]
candidates = sweep(base, SweepSpec(
    axes=[SweepAxis(params={"algorithm.ucb.rnfail.c": [0.5, 1.0, 2.0]})],
    seeds=[42, 43],
))
results = run_many(candidates, max_workers=1)
print(f"Completed {len(results)} UCB runs")
```

This expands three exploration settings x two seeds into six specifications, each with its own run directory and checkpoint namespace. Grid and zip axes are supported. Seeds repeat algorithmic randomness; use [protected evaluation](docs/protected-evaluation.md) to separate parameter tuning from evaluation and preserve independent observation units. See [configuration and CLI sweeps](docs/configuration.md) for complete YAML forms.

## Results and live observability

**Analyze the outcome and the cost of producing it.** COLEMAN records native CI quality metrics alongside process CPU time, elapsed time, and available memory measurements. Keep experiments local, or connect the optional monitoring stack for longer runs and parameter sweeps.

| Tool or workflow | What you can do |
| --- | --- |
| **Parquet + DuckDB / Polars** | Keep compressed, partitioned results and query build-level observations directly with SQL or DataFrames without a database server |
| **Embedded DuckDB sink** | Select `results.sink: duckdb` to write a local `coleman_results` table; process workers use separate database files by default |
| **ClickHouse sink** | Select `results.sink: clickhouse` and install `coleman[clickhouse]` to send native result rows to a shared analytical database |
| **OpenTelemetry + Prometheus + Grafana** | Export native metrics, add trace instrumentation, filter live runs by dataset/execution/policy/budget, and track CPU, RSS memory, and latency in a provisioned dashboard |
| **Runtime profiling** | Investigate CPU and memory hotspots with [Scalene and py-spy](docs/code-cost.md) |

After the [quick start](#quick-start), inspect the framework's recorded footprint from the same directory:

```python
import duckdb

with duckdb.connect() as connection:
    print(connection.sql("""
        SELECT policy, COUNT(*) AS observations,
               MAX(process_memory_peak_rss_mib) AS process_peak_rss_mib,
               AVG(process_cpu_utilization_percent) AS mean_sampled_cpu_percent,
               MAX(process_cpu_time_seconds) AS sampled_cpu_seconds,
               MAX(wall_time_seconds) AS sampled_elapsed_seconds
        FROM read_parquet('runs/*/results/**/*.parquet', hive_partitioning=1)
        GROUP BY policy
        ORDER BY policy
    """))
```

These are **COLEMAN process measurements**: CPU time and elapsed time accumulate within an execution attempt, and peak RSS is the process lifetime high-water mark. Several policies can share a process, so grouping samples by policy does not isolate one policy's resource cost. Unavailable readings remain `NULL`. The [measurement guide](docs/observability.md#understand-resource-measurements) explains platform support and sampling limits.

The [observability guide](docs/observability.md) connects a runnable example to Docker Compose, dashboard filters, result-sink configuration, and SQL. For generic learners, replay, and durable tasks, [typed lifecycle observations and operational measurements](docs/operational-qualification.md) track pending feedback age, queue pressure, and checkpoint or artifact sizes with explicit units and availability. Instrumentation can stay off, run through a no-op observer, or use a host-owned OpenTelemetry meter. Workload reports preserve limited outcomes and actual observed work without implying that every requested job completed. Live telemetry complements stored results; [operational accounting](docs/operational-pilot.md) and [resource replay](docs/resource-replay.md) cover the subject CI workload and its physical costs.

## Provenance

Every run retains its resolved specification, configuration-derived identity, environment provenance, Parquet results, and enabled checkpoints. Inspect and query them using the [first-run tutorial](docs/getting-started.md) and [analysis playbook](docs/analysis-playbook.md). The run ID identifies configuration; source-adapter receipts separately bind original input and output bytes.

For extensions and integrations, [versioned measurement records](docs/domain-results.md) retain units, semantics, logical identity, provenance, and explicit missing states. [Point-in-time observations](docs/point-in-time-observations.md) preserve what was available at each decision even after late results or corrections arrive. The [architecture guide](docs/setup.md) explains how these contracts connect to the runner, result sinks, telemetry, and artifact publication.

## Datasets

Choose the evidence type as well as the file format. Runnable data is useful before it qualifies for a claim about historical or future CI effectiveness.

| Source or laboratory | Usable workflow | Evidence scope |
| --- | --- | --- |
| [LRTS: Karaf, ActiveMQ, Log4j](docs/lrts-parquet-etl.md) | Original Jenkins reports -> analytical/native Parquet -> checkpointed replay; [separate stage views](docs/lrts-stage-views.md) | Historical observations with explicit post-hoc replay assumptions |
| [RTPTorrent: HikariCP](docs/rtptorrent-parquet-etl.md) | Verified ZIP64 archive -> class-level history -> bounded native replay | Class observations; source chronology and admission gaps remain visible |
| [LibSSH](docs/hcs-parquet-etl.md) | Original CSV/JSON -> WTS/VTS inputs -> native replay; [original CTest corroboration](docs/hcs-trace-evidence.md) | Variant/attempt-aware source evidence, including missing cells |
| [Westermo](docs/westermo-parquet-etl.md) | Original embedded-system results -> typed analytical Parquet | Preserves abnormal outcomes and unverified duration semantics |
| [Controlled Java](docs/java-fault-matrix.md), [Python](docs/python-source-capture.md), [C](docs/c-seeded-source-capture.md) | Pinned source/runtime -> raw process evidence -> offline validation | Controlled fault or constructed weakness observations |
| [CI stress laboratory](docs/ci-stress-laboratory.md) | Deterministic cases -> known truth -> native Parquet and replay | Constructed mechanism checks for drift, churn, rare failures, and late feedback |
| Druid, Retrofit, and Dune examples | Native/contextual/variant inputs in the checkout | Legacy examples with source-specific qualification limits |

The [dataset guide](docs/datasets.md) connects downloads, resource requirements, licenses, adapters, and the question each source answers. A full admitted historical cross-corpus confirmation has **not** been completed; see [evidence status](docs/roadmap.md). Negative and inconclusive findings remain valid results.

## Research background

COLEMAN (*Combinatorial VOlatiLE Multi-Armed BANdit*) originated in **test case prioritization in continuous integration (TCPCI)** and expanded to highly configurable software. Its scientific lineage connects directly to the workflows above:

| Original publication | Research contribution | Explore it in COLEMAN |
| --- | --- | --- |
| Prado Lima and Vergilio. [*A Multi-Armed Bandit Approach for Test Case Prioritization in Continuous Integration Environments*](https://doi.org/10.1109/TSE.2020.2992428). **IEEE Transactions on Software Engineering (TSE) 48(2), 453–465, 2022.** | Adaptive prioritization with feedback across changing CI test suites | [Bandit loop](docs/concepts.md), [policies](docs/policies.md), [experiments](docs/experiments.md) |
| Prado Lima, Mendonça, Vergilio and Assunção. [*Learning-based prioritization of test cases in continuous integration of highly-configurable software*](https://doi.org/10.1145/3382025.3414967). **SPLC, 2020.** | Learning-based prioritization in highly configurable software | [Whole-test-set and variant-test-set strategies](docs/highly-configurable.md) |
| The same authors. [*Cost-effective learning-based strategies for test case prioritization in continuous integration of highly-configurable software*](https://doi.org/10.1007/s10664-021-10093-3). **Empirical Software Engineering 27, article 133, 2022.** | Extended evaluation of WTS/VTS across variants and budgets | [LibSSH data and replay](docs/hcs-parquet-etl.md), [original CTest evidence](docs/hcs-trace-evidence.md) |

The [research guide](docs/research.md) also connects the original algorithm, dataset, data-leakage, and statistical-method papers to their corresponding features. Findings from an original study apply to its subjects and protocol; later policies and datasets require their own comparable evaluation.

## Citation

Use [CITATION.cff](CITATION.cff), or cite the original article:

```bibtex
@article{pradolima2022coleman,
  author = {Prado Lima, Jackson A. and Vergilio, Silvia Regina},
  title = {A Multi-Armed Bandit Approach for Test Case Prioritization in Continuous Integration Environments},
  journal = {IEEE Transactions on Software Engineering},
  year = {2022},
  volume = {48},
  number = {2},
  pages = {453--465},
  doi = {10.1109/TSE.2020.2992428}
}
```

## Contributing

Read [CONTRIBUTING.md](CONTRIBUTING.md) for development setup, NumPy-style docstrings, scientific conventions, and review checks. The [maintainability guide](docs/maintainability.md) explains the architecture and measured improvement priorities. Report vulnerabilities through [SECURITY.md](SECURITY.md). COLEMAN is distributed under the [MIT license](LICENSE).
