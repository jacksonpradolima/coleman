<p align="center">
  <img src="docs/assets/coleman-v5-hero.jpg" width="880" alt="COLEMAN v5.0: Modular Adaptive Decisions and Inspectable Evidence">
</p>

<h1 align="center">COLEMAN</h1>

<p align="center">
  <strong>Modular adaptive decisions with inspectable evidence.</strong><br>
  37 built-in MAB policies, standalone learners, continuous and finite solvers, resource and synthetic portfolio allocation, stateful control, off-policy evaluation, and flagship TCPCI workflows.
</p>

<p align="center">
  <a href="https://github.com/jacksonpradolima/coleman/releases/tag/v5.0.0"><img src="https://img.shields.io/badge/release-v5.0.0-4051b5?style=flat-square" alt="Release v5.0.0"></a>
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/python-3.14%2B-3776ab?style=flat-square" alt="Python 3.14+"></a>
  <a href="https://github.com/jacksonpradolima/coleman/actions/workflows/codecov.yml?query=branch%3Amain"><img src="https://img.shields.io/github/actions/workflow/status/jacksonpradolima/coleman/codecov.yml?branch=main&style=flat-square&label=tests" alt="Tests"></a>
  <a href="docs/quality-and-security.md#tests-and-coverage"><img src="https://img.shields.io/badge/coverage_gate-95%25-2ea44f?style=flat-square" alt="Configured coverage gate: 95%"></a>
  <a href="https://sonarcloud.io/summary/overall?id=jacksonpradolima_coleman4hcs"><img src="https://sonarcloud.io/api/project_badges/measure?project=jacksonpradolima_coleman4hcs&metric=security_rating" alt="Sonar security rating"></a>
  <a href="https://github.com/jacksonpradolima/coleman/actions/workflows/security-audit.yml"><img src="https://img.shields.io/github/actions/workflow/status/jacksonpradolima/coleman/security-audit.yml?branch=main&style=flat-square&label=pip--audit" alt="Dependency advisory audit"></a>
  <a href="https://github.com/jacksonpradolima/coleman/actions/workflows/docs.yml?query=branch%3Amain"><img src="https://img.shields.io/github/actions/workflow/status/jacksonpradolima/coleman/docs.yml?branch=main&style=flat-square&label=docs" alt="Documentation build"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-111111?style=flat-square" alt="License: MIT"></a>
</p>

<p align="center">
  <strong>2-dep core wheel</strong> (<code>pydantic</code> + <code>packaging</code>) &middot;
  <strong>37 MAB policies</strong> &middot;
  <strong>21 CLI commands</strong> &middot;
  <strong>stdio MCP</strong> &middot;
  <strong>Sigstore + CycloneDX SBOM</strong>
</p>

<p align="center">
  <a href="https://jacksonpradolima.github.io/coleman/">Docs</a> &middot;
  <a href="docs/releases/5.0.0.md">v5.0.0 Release Notes</a> &middot;
  <a href="docs/nutshell.md">In a Nutshell</a> &middot;
  <a href="#quick-start">Quick Start</a> &middot;
  <a href="#mab-policies-available">37 Policies</a> &middot;
  <a href="#datasets">Datasets</a> &middot;
  <a href="#research-background">Research</a> &middot;
  <a href="#quality-you-can-inspect">Quality &amp; Security</a> &middot;
  <a href="CONTRIBUTING.md">Contribute</a>
</p>

---

COLEMAN connects **eligible inputs -> proposed and executed decisions -> causal feedback -> inspectable evidence**. Start with a single component from the 2-dependency base wheel (expert mixtures, chosen-feedback bandits, online ridge forecasting, finite coverage, continuous or scenario-payoff allocation, synthetic portfolio accounting, preference models, hierarchical task pooling, stateful control checks, or off-policy evaluators), or opt into explicit extras (`[cli]`, `[ci]`, `[analytics]`, `[mcp]`, `[telemetry]`, `[clickhouse]`) for complete experiments, parameter sweeps, durable checkpoints, and flagship TCPCI workflows. Grounded in [TSE (2022)](https://doi.org/10.1109/TSE.2020.2992428), [SPLC (2020)](https://doi.org/10.1145/3382025.3414967), and [EMSE (2022)](https://doi.org/10.1007/s10664-021-10093-3). See [component installation](docs/core-installation.md) and [eight journeys](docs/journeys.md) or the [use-case gallery](docs/use-case-gallery.md).

## One platform, many domains

```mermaid
flowchart TD
    CORE["COLEMAN 5.0 Core: typed contracts, 37 MAB policies, solvers, OPE, durable state"]

    CORE --> CI["Software Testing and CI (Flagship): TCPCI, WTS/VTS, sweeps"]
    CORE --> ALLOC["Resource and Portfolio Allocation: continuous projection, scenario payoffs, synthetic portfolios"]
    CORE --> EXP["Experimentation and Ranking: preference learning, subset acquisition, multiobjective search"]
    CORE --> CTRL["Forecasting and Stateful Control: chronological context, task pooling, replay limits"]
    CORE --> AGENT["Policy Auditing and AI Agents: off-policy evaluation, CLI and MCP tools, JSON interchange"]

    style CORE fill:#312e81,stroke:#6366f1,stroke-width:2px,color:#ffffff
    style CI fill:#065f46,stroke:#10b981,stroke-width:1.5px,color:#ffffff
    style ALLOC fill:#1e3a8a,stroke:#3b82f6,stroke-width:1.5px,color:#ffffff
    style EXP fill:#7c2d12,stroke:#f97316,stroke-width:1.5px,color:#ffffff
    style CTRL fill:#581c87,stroke:#a855f7,stroke-width:1.5px,color:#ffffff
    style AGENT fill:#0f766e,stroke:#14b8a6,stroke-width:1.5px,color:#ffffff
```

## What you can build with COLEMAN

COLEMAN is domain-neutral at its core. Use the 2-dependency base wheel for standalone decision components in any domain, add durable execution and evaluation contracts as your workflow grows, or opt into `coleman[ci]` for the flagship TCPCI stack.

### Domain-neutral learners, solvers, and decision models

| Your goal | Available workflow |
| --- | --- |
| Combine competing experts with bounded loss | [Full-information expert mixtures](docs/expert-mixtures.md): `Hedge`, `AnytimeHedge`, and `FixedShare`, plus controlled coefficients with target sharing, hard bounds, release cadence, and L1 movement penalties |
| Learn only from the action you actually execute | [Standalone chosen-feedback learners](docs/discrete-feedback.md): sampled Exp3 with finite-grid selection mass, stationary UCB1, and complete owned RNG/state continuation |
| Condition decisions on chronological context | [Context-conditioned learning](docs/context-conditioned-learning.md): point-in-time feature contracts separating full-information conditional ridge from selected-action IPS contextual bandits |
| Share evidence across related tasks | [Hierarchical task pooling](docs/hierarchical-pooling.md): explicit `separate`, `pooled`, and `partially_pooled` expert mixtures with per-task priors and deduplicated shared evidence |
| Infer pairwise preferences and multiobjective targets | [Preference learning and multiobjective support](docs/preference-learning.md): L2-regularized Bradley-Terry pairwise inference and Wierzbicki reference-point search |
| Forecast online and choose feasible allocations | [Independent online ridge and continuous optimization](docs/continuous-decisions.md): eligible signed labels, coupled quadratic solves, projected online updates, and explicit net/cash/gross limits |
| Connect learning to a funded allocation path | [Synthetic portfolio experiment](docs/synthetic-portfolio.md): expert learners, ridge, and constrained solvers composed with exact modeled holdings, cash, drift, and own-path charges |
| Select finite subsets under a budget | [Coverage selection](docs/finite-coverage.md) and [subset actions with bounded acquisition](docs/subset-acquisition.md): explicit costs, solver certificates, equal allocation or successive halving, and resumable resource accounting |
| Allocate resources under declared scenarios | [Scenario-payoff allocation](docs/scenario-payoffs.md): signed outcomes, resource constraints, and conservative evidence handling |
| Enforce stateful control and replay boundaries | [Stateful control and adapter limits](docs/stateful-control.md): Gymnasium-comparable adapter that refuses one-step OPE and independent replay when actions alter future state or leave unreconciled external effects |

### Evaluation, durability, and runtime integration

| Your goal | Available workflow |
| --- | --- |
| Audit off-policy estimators before promotion | [Off-policy evaluation](docs/off-policy-evaluation.md): `ipw`, `snips`, `dr`, and `dm` with Kish ESS diagnostics, clipping/propensity bias bounds, fixed-sample Wald and Maurer-Pontil empirical Bernstein intervals, normal-mixture martingale confidence sequences, and first-class `unsupported` outcomes |
| Freeze an experiment before inspecting results | [Domain-neutral evaluation protocol](docs/evaluation-protocol.md) and [causal comparisons with conservative fallback](docs/prequential-comparisons.md): declared candidate laws, raw seed panels, independent-unit means, and preserved insufficient evidence |
| Compare metrics with conservative bounds | [Conservative bounded paired means](docs/bounded-paired-evaluation.md), [protected comparisons](docs/protected-evaluation.md), and [independent mathematical benchmarks](docs/decision-benchmarks.md) |
| Replay delayed feedback without leakage | [Typed delayed-feedback replay](docs/causal-replay.md): explicit maturity and receipt timestamps, immutable live decisions, and pending feedback |
| Resume stateful components after interruption | [Owned state and complete checkpoints](docs/state-recovery.md) and [versioned registry lifecycle](docs/registry-lifecycle.md): explicit RNG buffers, pending labels, predictor/cache state, 37-component recovery, and local acknowledgments |
| Run adaptive components as durable jobs or agent tools | [Typed task execution](docs/typed-execution.md), [application API and stdio MCP](docs/application-api.md), [isolated JSON interchange](docs/core-installation.md#isolated-runtime-interchange-subjourney), and [runner extensions](docs/extensibility.md) |
| Measure operational queues, latency, and resource limits | [Typed operational observations](docs/operational-qualification.md), optional bounded OpenTelemetry gauges, and [Scalene/py-spy profiling](docs/code-cost.md) |

### Flagship TCPCI and continuous-integration workflows

| Your goal | Available workflow |
| --- | --- |
| Compare adaptive CI prioritization policies | Native TCPCI runner (`coleman[ci]`), [concepts](docs/concepts.md), [input format](docs/input-data.md), [37 policies](#mab-policies-available), `RNFail`/`TimeRank` rewards, contextual inputs, [independent TCPCI problem mapping](docs/tcpci-problems.md), and [parameter sweeps](#sweep-engine) |
| Watch live runs and query analytical results | [Parquet, embedded DuckDB, or ClickHouse](#results-and-live-observability) plus [provisioned Grafana dashboards](docs/observability.md#watch-a-run) and [persisted CPU/memory samples](docs/observability.md#understand-resource-measurements) |
| Tune and resume durable CI experiments | [Durable experiment workflows](docs/durable-experiments.md), [typed `RunSpec` and quick start](#quick-start), [frozen comparable baselines](docs/comparable-baselines.md), and [operational pilot accounting](docs/operational-pilot.md) |
| Evaluate configurable software and CI corpora | [LibSSH -> WTS/VTS Parquet](docs/hcs-parquet-etl.md), [CTest corroboration](docs/hcs-trace-evidence.md), [WTS/VTS strategies](docs/highly-configurable.md), [source admission](docs/corpus-admission.md), [corpus evaluation](docs/corpus-evaluation.md), and [public Actions collection](docs/public-ci-feasibility.md) |
| Stress-test and collect controlled fault evidence | [CI stress laboratory](docs/ci-stress-laboratory.md), [controlled Java matrices](docs/java-fault-matrix.md), [Python source capture](docs/python-source-capture.md), and [pinned Juliet/GCC C capture](docs/c-seeded-source-capture.md) |

Each workflow keeps its own assumptions: a source conversion, controlled fault, mathematical check, off-policy audit, and historical policy comparison answer different questions. Follow the linked guide for a complete example and its supported evidence.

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

The original [bandit analysis](https://doi.org/10.1023/A:1013689704352), [LinUCB study](https://arxiv.org/abs/1003.0146), and [combinatorial framework](https://proceedings.mlr.press/v28/chen13a.html) provide the theoretical foundations. A policy name alone does not establish that a domain adaptation satisfies a theorem's assumptions or outperforms simple comparators.

## Quick start

Use **Python 3.14 or newer** in a virtual environment. Pin the signed 5.0.0 wheel and verify its SHA-256 before installation (the bare PyPI name `coleman` belongs to another project):

```bash
WHEEL="https://github.com/jacksonpradolima/coleman/releases/download/v5.0.0/coleman-5.0.0-py3-none-any.whl#sha256=08ba80105c4e26bcff6aa43e6527b45544615aff574c6e0c5f1e9ff250f56fdd"

# Base wheel (pydantic + packaging only) for standalone learners, solvers, and OPE
python -m pip install "$WHEEL"

# Optional extras from the same pinned wheel (for native TCPCI and CLI)
python -m pip install "coleman[ci,cli] @ $WHEEL"
```

For base-wheel standalone scripts (`examples/learning/references.py`) and all extras (`[cli]`, `[ci]`, `[analytics]`, `[mcp]`, `[telemetry]`, `[clickhouse]`), see [component installation](docs/core-installation.md).

### Flagship TCPCI example (requires `coleman[ci]`)

Save the following as `first_run.py` in an empty directory after installing `coleman[ci]`. It creates a small authored history, runs `Random` and `UCB`, and prints the result directory. Durations are in seconds (`s`).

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
