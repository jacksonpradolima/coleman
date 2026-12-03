"""Versioned additive cross-domain trajectory benchmark contracts.

These contracts sit alongside the unchanged finite-model ``BenchmarkSuite`` and
``BenchmarkReport`` version-1 contracts in ``coleman.benchmarks``. They keep
mechanics correctness, compatibility, operational qualification and empirical
efficacy strictly separate, enforce explicit pre-declared work ceilings, and
retain the 18-family continuing expansion ledger without promoting planned
adapters into mandatory v5.0 delivery.
"""

from __future__ import annotations

from fractions import Fraction
from typing import Annotated, Literal, Self

from pydantic import AwareDatetime, Field, model_validator

from coleman.benchmarks.contracts import ExactFraction
from coleman.benchmarks.report import BenchmarkEnvironment
from coleman.core.base import CoreContract, CoreImmutable
from coleman.core.numeric import Binary64
from coleman.core.primitives import Fingerprint, Identifier, canonical_json, fingerprint

MechanicsStatus = Literal["passed", "failed", "unverified", "not_applicable"]
CompatibilityStatus = Literal["passed", "failed", "unverified", "not_applicable"]
OperationalStatus = Literal["passed", "failed", "unverified", "not_applicable"]
EfficacyStatus = Literal[
    "not_qualified",
    "insufficient_evidence",
    "retained_baseline",
    "inconclusive",
    "negative",
    "not_applicable",
]
FamilyKind = Literal[
    "tcpci",
    "synthetic_portfolio",
    "resource_acquisition",
    "stationary_ucb1",
    "reversal_exp3",
    "fair_iid_negative_control",
]
ExpansionBatch = Literal[
    "1_initial_pilots",
    "2_scientific_acquisition",
    "3_logged_contextual_constrained",
    "4_systems",
]
ExpansionImplStatus = Literal["planned", "source_blocked", "deferred", "rejected"]
ReportStatus = Literal["complete", "partial", "failed"]

NonNegativeInt = Annotated[int, Field(strict=True, ge=0, le=2**53)]
PositiveInt = Annotated[int, Field(strict=True, ge=1, le=2**53)]
SeedInt = Annotated[int, Field(strict=True, ge=0, le=2**63 - 1)]


class QualificationStatuses(CoreImmutable):
    """Separate the four orthogonal qualification dimensions without one universal score.

    Attributes
    ----------
    mechanics : {'passed', 'failed', 'unverified', 'not_applicable'}
        Agreement with independent mathematical references and invariants.
    compatibility : {'passed', 'failed', 'unverified', 'not_applicable'}
        Contract round-trip, version rejection and legacy-reader preservation.
    operational : {'passed', 'failed', 'unverified', 'not_applicable'}
        Real component execution, bounded work, checkpoint recovery and idempotency.
    empirical_efficacy : str
        Separate empirical-value disposition. Passing synthetic or replicate
        mechanics never upgrades this field to an empirical efficacy claim.
    """

    mechanics: MechanicsStatus
    compatibility: CompatibilityStatus
    operational: OperationalStatus
    empirical_efficacy: EfficacyStatus


class WorkBudget(CoreImmutable):
    """Explicit pre-declared compute, trace and artifact bounds checked before execution.

    Attributes
    ----------
    max_chosen_outcomes : int
        Ceiling on chosen bandit/policy decision outcomes across declared worlds.
    max_learner_updates : int
        Ceiling on actual adaptive learner state updates.
    max_source_draws : int
        Ceiling on underlying source-world draws generated across all cases.
    max_oracle_checks : int
        Ceiling on independent mathematical oracle evaluations.
    max_replay_steps : int
        Ceiling on interruption, recovery and replay verification steps.
    max_trace_units : int
        Ceiling on retained trace/summary records in the report.
    max_artifact_bytes : int
        Ceiling on combined UTF-8 JSON and Markdown publication bytes (up to 64 MiB).
    """

    max_chosen_outcomes: PositiveInt = 4096
    max_learner_updates: PositiveInt = 2048
    max_source_draws: PositiveInt = 4096
    max_oracle_checks: PositiveInt = 512
    max_replay_steps: PositiveInt = 512
    max_trace_units: PositiveInt = 256
    max_artifact_bytes: Annotated[int, Field(strict=True, ge=1024, le=67108864)] = 33554432


class WorkAccounting(CoreImmutable):
    """Observed resource counts separated by physical and logical responsibility.

    Attributes
    ----------
    chosen_outcomes : int
        Total executed chosen-action outcomes across bandit/negative-control runs.
    learner_updates : int
        Total adaptive learner updates executed (distinct from fixed baselines).
    source_draws : int
        Total underlying source-world random draws generated.
    oracle_checks : int
        Total independent mathematical reference checks executed.
    replay_steps : int
        Total replay/recovery/checkpoint verification steps executed.
    trace_units : int
        Total structured scenario/family records retained in the report.
    """

    chosen_outcomes: NonNegativeInt = 0
    learner_updates: NonNegativeInt = 0
    source_draws: NonNegativeInt = 0
    oracle_checks: NonNegativeInt = 0
    replay_steps: NonNegativeInt = 0
    trace_units: NonNegativeInt = 0

    def within(self, budget: WorkBudget) -> bool:
        """Return whether every observed counter fits within the declared budget.

        Parameters
        ----------
        budget : WorkBudget
            Pre-declared upper bounds for the benchmark protocol.

        Returns
        -------
        bool
            True only when every counter is at or below its declared ceiling.
        """
        return (
            self.chosen_outcomes <= budget.max_chosen_outcomes
            and self.learner_updates <= budget.max_learner_updates
            and self.source_draws <= budget.max_source_draws
            and self.oracle_checks <= budget.max_oracle_checks
            and self.replay_steps <= budget.max_replay_steps
            and self.trace_units <= budget.max_trace_units
        )

    def add(self, other: WorkAccounting) -> WorkAccounting:
        """Sum two disjoint work-accounting records without mutating either.

        Parameters
        ----------
        other : WorkAccounting
            Additional observed work counters to combine.

        Returns
        -------
        WorkAccounting
            Combined non-negative accounting totals.
        """
        return WorkAccounting(
            chosen_outcomes=self.chosen_outcomes + other.chosen_outcomes,
            learner_updates=self.learner_updates + other.learner_updates,
            source_draws=self.source_draws + other.source_draws,
            oracle_checks=self.oracle_checks + other.oracle_checks,
            replay_steps=self.replay_steps + other.replay_steps,
            trace_units=self.trace_units + other.trace_units,
        )


class BanditCaseSpec(CoreImmutable):
    """Frozen specification for one chosen-only bandit benchmark family.

    Attributes
    ----------
    case_id : str
        Unique case identifier prefixing every candidate identity.
    family : {'stationary_ucb1', 'reversal_exp3'}
        Required partial-feedback benchmark family.
    worlds : int
        Number of synthetic model-replicate worlds (not empirical observations).
    rounds : int
        Number of sequential decision rounds per world.
    arm_ids : tuple of str
        Fixed canonical arm identifiers.
    first_half_means : tuple of ExactFraction
        Exact Bernoulli arm means for the first half of rounds (or all rounds
        when stationary).
    second_half_means : tuple of ExactFraction
        Exact Bernoulli arm means for the second half of rounds.
    exp3_gamma : ExactFraction or None
        Exact rational Exp3 exploration coefficient when ``family`` is
        ``reversal_exp3``; must be null for ``stationary_ucb1``.
    source_seed : int
        Owned seed for synthetic source-world generation, separate from policy RNG.
    policy_seed : int
        Owned seed for randomized policy execution (Exp3/uniform).
    replay_coordinate : int
        Distinct replay coordination label, separate from RNG seeds.
    empirical_observation_units : Literal[0]
        Synthetic model replicates always contribute zero empirical units.
    """

    case_id: Identifier
    family: Literal["stationary_ucb1", "reversal_exp3"]
    worlds: Annotated[int, Field(strict=True, ge=1, le=64)] = 20
    rounds: Annotated[int, Field(strict=True, ge=2, le=64)] = 32
    arm_ids: Annotated[tuple[Identifier, ...], Field(min_length=2, max_length=8)] = ("arm-a", "arm-b")
    first_half_means: Annotated[tuple[ExactFraction, ...], Field(min_length=2, max_length=8)]
    second_half_means: Annotated[tuple[ExactFraction, ...], Field(min_length=2, max_length=8)]
    exp3_gamma: ExactFraction | None = None
    source_seed: SeedInt = 101
    policy_seed: SeedInt = 202
    replay_coordinate: NonNegativeInt = 1
    empirical_observation_units: Literal[0] = 0

    @model_validator(mode="after")
    def _validate_bandit(self) -> Self:
        """Ensure arm counts, probabilities, even reversal horizon and profile params match."""
        count = len(self.arm_ids)
        if len(set(self.arm_ids)) != count:
            raise ValueError("Bandit arm identifiers must be unique")
        if len(self.first_half_means) != count or len(self.second_half_means) != count:
            raise ValueError("Arm mean schedules must match the declared arm count")
        for prob in (*self.first_half_means, *self.second_half_means):
            if prob < 0 or prob > 1:
                raise ValueError("Bandit Bernoulli arm means must lie in [0, 1]")
        if self.rounds % 2 != 0:
            raise ValueError("Bandit benchmark horizon must be even for exact half-horizon schedules")
        if self.family == "reversal_exp3":
            if self.exp3_gamma is None or self.exp3_gamma <= 0 or self.exp3_gamma > 1:
                raise ValueError("reversal_exp3 requires exp3_gamma in (0, 1]")
        elif self.exp3_gamma is not None:
            raise ValueError("stationary_ucb1 must declare exp3_gamma=None")
        return self


class FairDrawCaseSpec(CoreImmutable):
    """Frozen specification for the fair independent-draw negative control.

    Attributes
    ----------
    case_id : str
        Unique case identifier.
    symbols : int
        Number of equally likely symbols ``N`` per draw (2..8 for exact enumeration).
    rounds : int
        Number of independent draws ``T`` in the exact joint-null enumeration.
    ticket_price : ExactFraction
        Paid price per single ticket, separate from learner loss and physical work.
    hit_payout : ExactFraction
        Gross payout per matching ticket (no prize-pool splitting).
    matched_ticket_budgets : tuple of int
        Distinct ticket counts ``k`` in ``1..symbols`` verifying ``P(hit) = k / N``.
    observed_worlds : int
        Number of finite-sample paired worlds simulated to demonstrate retained lucky wins.
    source_seed : int
        Owned seed for finite-sample draw generation.
    policy_seed : int
        Owned seed for randomized learner comparison on fair draws.
    empirical_observation_units : Literal[0]
        Negative-control simulation contributes zero empirical units.
    """

    case_id: Identifier = "fair-iid-negative-control-v1"
    symbols: Annotated[int, Field(strict=True, ge=2, le=8)] = 4
    rounds: Annotated[int, Field(strict=True, ge=1, le=5)] = 3
    ticket_price: ExactFraction = Fraction(1, 4)
    hit_payout: ExactFraction = Fraction(1)
    matched_ticket_budgets: Annotated[tuple[PositiveInt, ...], Field(min_length=1, max_length=8)] = (1, 2, 3)
    observed_worlds: Annotated[int, Field(strict=True, ge=1, le=64)] = 16
    source_seed: SeedInt = 303
    policy_seed: SeedInt = 404
    empirical_observation_units: Literal[0] = 0

    @model_validator(mode="after")
    def _validate_fair_draw(self) -> Self:
        """Bound exact enumeration size and validate ticket budgets and accounting terms."""
        if self.symbols**self.rounds > 4096:
            raise ValueError("Exact fair-draw path enumeration is capped at 4096 paths")
        if self.ticket_price < 0 or self.hit_payout < 0:
            raise ValueError("Ticket price and hit payout must be nonnegative")
        if len(set(self.matched_ticket_budgets)) != len(self.matched_ticket_budgets):
            raise ValueError("Matched ticket budgets must be unique")
        for count in self.matched_ticket_budgets:
            if count > self.symbols:
                raise ValueError("Distinct ticket budget cannot exceed the number of symbols")
        return self


class ExpansionFamilyRecord(CoreImmutable):
    """One identifiable continuing v5.x expansion family in the 18-family map.

    Attributes
    ----------
    family_id : str
        Canonical ledger identifier (``E01`` through ``E18``).
    issue_number : int
        Public GitHub tracking issue number for this family.
    name : str
        Human-readable decision problem family name.
    batch : ExpansionBatch
        Staged implementation batch (4 initial pilots + 14 subsequent families).
    source_status : str
        Source-admission status (identified vs admitted; never silently admitted).
    implementation_status : ExpansionImplStatus
        Current adapter status; planned/deferred never counts as shipped.
    qualification_status : Literal['unqualified']
        Operational qualification status for planned expansion adapters.
    empirical_efficacy_status : Literal['not_qualified']
        Empirical efficacy status; upstream paper tables are never COLEMAN claims.
    next_gate : str
        Explicit next entry/qualification gate required before implementation.
    required_for_v5_0 : Literal[False]
        All 18 expansion families remain continuing v5.x work outside v5.0.0.
    """

    family_id: Identifier
    issue_number: PositiveInt
    name: Identifier
    batch: ExpansionBatch
    source_status: Identifier
    implementation_status: ExpansionImplStatus = "planned"
    qualification_status: Literal["unqualified"] = "unqualified"
    empirical_efficacy_status: Literal["not_qualified"] = "not_qualified"
    next_gate: Identifier
    required_for_v5_0: Literal[False] = False


class ExpansionLedger(CoreContract):
    """Authoritative 18-family continuing v5.x status ledger snapshot.

    Attributes
    ----------
    owner_issue : int
        Continuing program owner issue (``#382``).
    first_four_gate_issue : int
        Review gate issue after the four initial pilots (``#387``).
    separate_historical_issues : tuple of int
        Historical finance tasks (``#402``, ``#403``, ``#404``), explicitly
        separate from the 18-family count.
    families : tuple of ExpansionFamilyRecord
        Exactly 18 identifiable families: 4 initial pilots and 14 subsequent.
    """

    owner_issue: PositiveInt = 382
    first_four_gate_issue: PositiveInt = 387
    separate_historical_issues: tuple[PositiveInt, ...] = (402, 403, 404)
    families: tuple[ExpansionFamilyRecord, ...]

    @model_validator(mode="after")
    def _validate_ledger(self) -> Self:
        """Enforce exact 18-family count, 4 initial pilots and unique IDs/issues."""
        if len(self.families) != 18:
            raise ValueError("Expansion ledger must contain exactly 18 identifiable family records")
        ids = [item.family_id for item in self.families]
        if len(set(ids)) != 18:
            raise ValueError("Expansion family identifiers must be unique")
        issues = [item.issue_number for item in self.families]
        if len(set(issues)) != 18:
            raise ValueError("Expansion family tracking issues must be unique")
        pilots = sum(1 for item in self.families if item.batch == "1_initial_pilots")
        if pilots != 4:
            raise ValueError("Expansion ledger must declare exactly 4 initial pilot families")
        return self


class TrajectoryManifest(CoreContract):
    """Reproducible public cross-domain benchmark manifest (schema version 1).

    Attributes
    ----------
    manifest_id : str
        Logical identifier for this benchmark manifest.
    families : tuple of FamilyKind
        Ordered unique execution families to run.
    stationary_ucb1 : BanditCaseSpec
        Stationary chosen-only UCB1 benchmark protocol.
    reversal_exp3 : BanditCaseSpec
        Oblivious-sequence symmetric-reversal sampled Exp3 protocol.
    fair_draw : FairDrawCaseSpec
        Fair independent-draw negative-control protocol.
    work_budget : WorkBudget
        Pre-declared compute, trace and publication ceilings.
    expansion_ledger : ExpansionLedger
        Exact 18-family continuing status snapshot.
    """

    manifest_id: Identifier = "coleman-v5-cross-domain-trajectory-v1"
    families: Annotated[tuple[FamilyKind, ...], Field(min_length=1, max_length=6)] = (
        "tcpci",
        "synthetic_portfolio",
        "resource_acquisition",
        "stationary_ucb1",
        "reversal_exp3",
        "fair_iid_negative_control",
    )
    stationary_ucb1: BanditCaseSpec
    reversal_exp3: BanditCaseSpec
    fair_draw: FairDrawCaseSpec
    work_budget: WorkBudget = Field(default_factory=WorkBudget)
    expansion_ledger: ExpansionLedger

    @model_validator(mode="after")
    def _validate_manifest(self) -> Self:
        """Ensure unique family list, matching bandit specs and feasible pre-flight budget."""
        if len(set(self.families)) != len(self.families):
            raise ValueError("Manifest execution families must be unique")
        if self.stationary_ucb1.family != "stationary_ucb1":
            raise ValueError("stationary_ucb1 spec must declare family='stationary_ucb1'")
        if self.reversal_exp3.family != "reversal_exp3":
            raise ValueError("reversal_exp3 spec must declare family='reversal_exp3'")
        if self.stationary_ucb1.case_id == self.reversal_exp3.case_id:
            raise ValueError("Bandit benchmark case identifiers must be distinct")
        planned_outcomes = 0
        planned_updates = 0
        planned_draws = 0
        if "stationary_ucb1" in self.families:
            planned_outcomes += self.stationary_ucb1.worlds * self.stationary_ucb1.rounds * 3
            planned_updates += self.stationary_ucb1.worlds * self.stationary_ucb1.rounds
            planned_draws += (
                self.stationary_ucb1.worlds * self.stationary_ucb1.rounds * len(self.stationary_ucb1.arm_ids)
            )
        if "reversal_exp3" in self.families:
            planned_outcomes += self.reversal_exp3.worlds * self.reversal_exp3.rounds * 3
            planned_updates += self.reversal_exp3.worlds * self.reversal_exp3.rounds
            planned_draws += self.reversal_exp3.worlds * self.reversal_exp3.rounds * len(self.reversal_exp3.arm_ids)
        if "fair_iid_negative_control" in self.families:
            planned_outcomes += self.fair_draw.observed_worlds * self.fair_draw.rounds * 2
            planned_draws += self.fair_draw.observed_worlds * self.fair_draw.rounds
        if planned_outcomes > self.work_budget.max_chosen_outcomes:
            raise ValueError("Planned bandit chosen outcomes exceed declared work_budget.max_chosen_outcomes")
        if planned_updates > self.work_budget.max_learner_updates:
            raise ValueError("Planned learner updates exceed declared work_budget.max_learner_updates")
        if planned_draws > self.work_budget.max_source_draws:
            raise ValueError("Planned source draws exceed declared work_budget.max_source_draws")
        return self


class MechanicsCheckOutcome(CoreImmutable):
    """Independent mathematical oracle verification record for one required mechanism.

    Attributes
    ----------
    check_id : str
        Unique mechanics check identifier.
    source_issue : str
        Originating requirement reference (e.g., ``#368``, ``#357``, ``#365``, ``#378``).
    status : {'passed', 'failed'}
        Whether production output matched the independent oracle within tolerance.
    tolerance : str
        Explicit justified numeric tolerance (``"0"`` for exact rational checks).
    expected_summary : str
        Concise independent oracle result description.
    observed_summary : str
        Concise production component result description.
    notes : str
        Explicit scope or edge-case disposition (e.g. infeasibility, leakage refusal).
    """

    check_id: Identifier
    source_issue: Identifier
    status: Literal["passed", "failed"]
    tolerance: Identifier
    expected_summary: Identifier
    observed_summary: Identifier
    notes: Identifier


class BanditMethodSummary(CoreImmutable):
    """Per-candidate aggregate across synthetic model-replicate worlds.

    Attributes
    ----------
    candidate_id : str
        Case-qualified candidate identity (e.g., ``stationary-ucb1::ucb1``).
    method : Literal['ucb1', 'exp3', 'fixed_arm_a', 'uniform']
        Underlying policy or matched baseline.
    worlds : int
        Number of model-replicate worlds executed.
    rounds : int
        Rounds per world.
    mean_total_reward : float
        Mean cumulative reward across replicate worlds.
    min_total_reward : float
        Minimum cumulative reward across replicate worlds.
    max_total_reward : float
        Maximum cumulative reward across replicate worlds.
    mean_pseudo_regret_vs_expected_best : float
        Mean ``max_a E[sum_t R_{a,t}] - realized_policy_reward`` across worlds.
    mean_realized_gap_vs_hindsight_best : float
        Mean ``max_a sum_t R_{a,t} - realized_policy_reward`` across worlds.
    chosen_outcomes : int
        Total chosen outcomes executed for this candidate.
    learner_updates : int
        Actual learner updates (zero for non-learning baselines).
    """

    candidate_id: Identifier
    method: Literal["ucb1", "exp3", "fixed_arm_a", "uniform"]
    worlds: PositiveInt
    rounds: PositiveInt
    mean_total_reward: Binary64
    min_total_reward: Binary64
    max_total_reward: Binary64
    mean_pseudo_regret_vs_expected_best: Binary64
    mean_realized_gap_vs_hindsight_best: Binary64
    chosen_outcomes: NonNegativeInt
    learner_updates: NonNegativeInt


class BanditPairComparison(CoreImmutable):
    """Paired replicate comparison between an adaptive candidate and one matched baseline.

    Attributes
    ----------
    adaptive_candidate_id : str
        Case-qualified adaptive learner identity.
    baseline_candidate_id : str
        Case-qualified matched baseline identity evaluated on the same source worlds.
    paired_worlds : int
        Number of paired model-replicate worlds.
    mean_difference : float
        Mean ``adaptive - baseline`` cumulative reward across paired worlds.
    adaptive_wins : int
        Number of worlds where adaptive exceeded baseline strictly.
    ties : int
        Number of worlds where adaptive equaled baseline.
    baseline_wins : int
        Number of worlds where baseline exceeded adaptive strictly.
    empirical_observation_units : Literal[0]
        Explicit reminder that model replicates provide zero empirical units.
    """

    adaptive_candidate_id: Identifier
    baseline_candidate_id: Identifier
    paired_worlds: PositiveInt
    mean_difference: Binary64
    adaptive_wins: NonNegativeInt
    ties: NonNegativeInt
    baseline_wins: NonNegativeInt
    empirical_observation_units: Literal[0] = 0


class FairDrawSummary(CoreImmutable):
    """Exact joint-null enumeration and finite-sample negative-control summary.

    Attributes
    ----------
    total_paths : int
        Exact number of enumerated source paths ``N**T``.
    difference_distribution : dict of str to ExactFraction
        Exact rational probabilities for ``D = successes(A) - successes(B)``.
    exact_mean_difference : ExactFraction
        Exact rational expectation ``E[D]`` (zero under fair IID draws).
    exact_joint_variance : ExactFraction
        Exact rational variance ``Var(D)`` under shared draws (``5/4`` for N=4, T=3).
    independent_binomial_variance : ExactFraction
        Incorrect independent-binomial variance ``Var(A) + Var(B)`` (``9/8`` for N=4, T=3),
        retained explicitly to show why shared-draw joint nulls are required.
    predeclared_lead_probabilities : dict of str to ExactFraction
        Exact probabilities for the six predeclared lead events (``A>=1..3``, ``B>=1..3``).
    expected_gross_payout : ExactFraction
        Expected gross payout per policy over ``T`` rounds.
    expected_paid_cost : ExactFraction
        Expected ticket cost per policy over ``T`` rounds.
    expected_net_outcome : ExactFraction
        Expected net outcome (``gross - paid``), separate from learner loss and work.
    matched_budget_probabilities : dict of str to ExactFraction
        Exact ``k / N`` single-round hit probabilities for each distinct ticket budget ``k``.
    simulated_lucky_win_worlds : int
        Count of finite-sample worlds where one policy beat the other strictly;
        lucky wins are explicitly retained, never suppressed.
    predictive_edge_claimed : Literal[False]
        Under fair IID draws no predictive advantage exists or is claimed.
    """

    total_paths: PositiveInt
    difference_distribution: dict[str, ExactFraction]
    exact_mean_difference: ExactFraction
    exact_joint_variance: ExactFraction
    independent_binomial_variance: ExactFraction
    predeclared_lead_probabilities: dict[str, ExactFraction]
    expected_gross_payout: ExactFraction
    expected_paid_cost: ExactFraction
    expected_net_outcome: ExactFraction
    matched_budget_probabilities: dict[str, ExactFraction]
    simulated_lucky_win_worlds: NonNegativeInt
    predictive_edge_claimed: Literal[False] = False


class FamilyOutcome(CoreImmutable):
    """Structured execution result for one required cross-domain benchmark family.

    Attributes
    ----------
    family : FamilyKind
        Benchmark family executed.
    case_id : str
        Specific case identifier within this family.
    statuses : QualificationStatuses
        Four orthogonal qualification statuses (never one universal score).
    work : WorkAccounting
        Observed resource counters for this family.
    expected_fixed_arm_comparator : ExactFraction or None
        Exact ``max_a E[sum_t R_{a,t}]`` for bandit families; null otherwise.
    expected_hindsight_comparator : ExactFraction or None
        Exact PGF/CDF ``E[max_a sum_t R_{a,t}]`` for bandit families; null otherwise.
    bandit_methods : tuple of BanditMethodSummary
        Per-candidate summaries for bandit families.
    bandit_pairs : tuple of BanditPairComparison
        Paired replicate contrasts for bandit families.
    fair_draw : FairDrawSummary or None
        Exact joint-null and negative-control summary for ``fair_iid_negative_control``.
    mechanics_checks : tuple of MechanicsCheckOutcome
        Independent mathematical reference checks attached to this family.
    edge_cases_verified : tuple of str
        Explicit edge cases verified (ties, negative effects, missing/delayed feedback,
        regime change, recovery, constraint violations, etc.).
    elapsed_ns : int
        Observed wall-clock nanoseconds (observational only, not a pass/fail gate).
    notes : str
        Honest interpretation and scope limitations.
    """

    family: FamilyKind
    case_id: Identifier
    statuses: QualificationStatuses
    work: WorkAccounting
    expected_fixed_arm_comparator: ExactFraction | None = None
    expected_hindsight_comparator: ExactFraction | None = None
    bandit_methods: tuple[BanditMethodSummary, ...] = ()
    bandit_pairs: tuple[BanditPairComparison, ...] = ()
    fair_draw: FairDrawSummary | None = None
    mechanics_checks: tuple[MechanicsCheckOutcome, ...] = ()
    edge_cases_verified: tuple[Identifier, ...] = ()
    elapsed_ns: NonNegativeInt = 0
    notes: Identifier


class TrajectoryAttemptFailure(CoreImmutable):
    """Retained failed or interrupted attempt record across checkpoints.

    Attributes
    ----------
    attempt_index : int
        Monotonic zero-based attempt index.
    family : FamilyKind
        Family being executed when the failure or interruption occurred.
    reason : str
        Explicit error or interruption classification.
    recorded_at : Timestamp
        Aware UTC timestamp when the attempt ended.
    work : WorkAccounting
        Known work already consumed before the failure.
    """

    attempt_index: NonNegativeInt
    family: FamilyKind
    reason: Identifier
    recorded_at: AwareDatetime
    work: WorkAccounting


class TrajectoryCheckpoint(CoreContract):
    """Immutable resumable checkpoint for cross-domain trajectory benchmarks.

    Attributes
    ----------
    manifest : TrajectoryManifest
        Exact frozen manifest; resume rejects any manifest mismatch.
    environment : BenchmarkEnvironment
        Captured runtime environment; resume rejects environment drift.
    completed_families : tuple of FamilyOutcome
        Ordered verified prefix of completed families.
    prior_failures : tuple of TrajectoryAttemptFailure
        Retained history of any failed or interrupted attempts.
    """

    manifest: TrajectoryManifest
    environment: BenchmarkEnvironment
    completed_families: tuple[FamilyOutcome, ...] = ()
    prior_failures: tuple[TrajectoryAttemptFailure, ...] = ()

    @model_validator(mode="after")
    def _validate_checkpoint(self) -> Self:
        """Ensure completed families form an exact prefix of manifest.families."""
        expected = self.manifest.families[: len(self.completed_families)]
        actual = tuple(item.family for item in self.completed_families)
        if actual != expected:
            raise ValueError("Checkpoint completed_families must match an exact prefix of manifest.families")
        return self


class TrajectoryReport(CoreContract):
    """Machine-readable cross-domain benchmark report (schema version 1).

    Attributes
    ----------
    status : {'complete', 'partial', 'failed'}
        Execution completion status across all declared manifest families.
    manifest : TrajectoryManifest
        Exact frozen benchmark manifest and 18-family continuing ledger snapshot.
    environment : BenchmarkEnvironment
        Captured runtime/interpreter/platform metadata.
    overall_statuses : QualificationStatuses
        Aggregated orthogonal qualification statuses (no universal score).
    total_work : WorkAccounting
        Combined observed work across all completed families and failures.
    family_outcomes : tuple of FamilyOutcome
        Ordered per-family results with independent oracle verifications.
    prior_failures : tuple of TrajectoryAttemptFailure
        Preserved history of any interrupted or failed attempts.
    mathematical_identity : Fingerprint
        Deterministic SHA-256 fingerprint of manifest + mathematical outcomes
        (excluding wall-clock timings and host environment).
    """

    status: ReportStatus
    manifest: TrajectoryManifest
    environment: BenchmarkEnvironment
    overall_statuses: QualificationStatuses
    total_work: WorkAccounting
    family_outcomes: tuple[FamilyOutcome, ...]
    prior_failures: tuple[TrajectoryAttemptFailure, ...] = ()
    mathematical_identity: Fingerprint

    def _summed_work(self) -> WorkAccounting:
        """Sum observed work across completed families and recorded failures."""
        total = WorkAccounting()
        for item in (*self.family_outcomes, *self.prior_failures):
            total = total.add(item.work)
        return total

    @model_validator(mode="after")
    def _validate_report(self) -> Self:
        """Verify mathematical identity, work-budget compliance and family prefix."""
        expected_identity = compute_mathematical_identity(self.manifest, self.family_outcomes)
        if self.mathematical_identity != expected_identity:
            raise ValueError("TrajectoryReport mathematical_identity does not match its content")
        if not self.total_work.within(self.manifest.work_budget):
            raise ValueError("TrajectoryReport total_work exceeds declared manifest work_budget")
        if self.total_work != self._summed_work():
            raise ValueError("TrajectoryReport total_work does not match summed family and failure work")
        expected_prefix = self.manifest.families[: len(self.family_outcomes)]
        if tuple(item.family for item in self.family_outcomes) != expected_prefix:
            raise ValueError("TrajectoryReport family_outcomes must match an exact prefix of manifest.families")
        if self.status == "complete" and len(self.family_outcomes) != len(self.manifest.families):
            raise ValueError("A complete TrajectoryReport must contain all declared manifest families")
        return self

    def checkpoint(self) -> TrajectoryCheckpoint:
        """Export an immutable resumable checkpoint preserving all prior attempts.

        Returns
        -------
        TrajectoryCheckpoint
            Complete resumable checkpoint bound to this manifest and environment.
        """
        return TrajectoryCheckpoint(
            schema_version=1,
            manifest=self.manifest,
            environment=self.environment,
            completed_families=self.family_outcomes,
            prior_failures=self.prior_failures,
        )

    def markdown(self) -> str:
        """Render a human-readable Markdown summary with explicit status separation.

        Returns
        -------
        str
            Deterministic UTF-8 Markdown report separating mechanics,
            compatibility, operational qualification and empirical efficacy.
        """
        budget = self.manifest.work_budget
        work = self.total_work
        lines = [
            f"# Cross-Domain Trajectory Benchmark Report (`{self.manifest.manifest_id}`)",
            "",
            f"- **Status**: `{self.status}`",
            f"- **Mathematical identity**: `{self.mathematical_identity}`",
            f"- **Content fingerprint**: `{self.fingerprint}`",
            f"- **Mechanics**: `{self.overall_statuses.mechanics}` | "
            f"**Compatibility**: `{self.overall_statuses.compatibility}` | "
            f"**Operational**: `{self.overall_statuses.operational}` | "
            f"**Empirical efficacy**: `{self.overall_statuses.empirical_efficacy}`",
            "",
            "## Work Accounting",
            "",
            "| Counter | Observed | Budget |",
            "| --- | ---: | ---: |",
            f"| Chosen outcomes | {work.chosen_outcomes} | {budget.max_chosen_outcomes} |",
            f"| Learner updates | {work.learner_updates} | {budget.max_learner_updates} |",
            f"| Source draws | {work.source_draws} | {budget.max_source_draws} |",
            f"| Oracle checks | {work.oracle_checks} | {budget.max_oracle_checks} |",
            f"| Replay steps | {work.replay_steps} | {budget.max_replay_steps} |",
            f"| Trace units | {work.trace_units} | {budget.max_trace_units} |",
            "",
            "## Executed Families",
            "",
            "| Family | Case | Mechanics | Compatibility | Operational | Empirical efficacy |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
        for outcome in self.family_outcomes:
            s = outcome.statuses
            lines.append(
                f"| `{outcome.family}` | `{outcome.case_id}` | `{s.mechanics}` | "
                f"`{s.compatibility}` | `{s.operational}` | `{s.empirical_efficacy}` |"
            )
        lines.extend(
            [
                "",
                "## Continuing 18-Family Expansion Ledger (v5.x, non-blocking)",
                "",
                f"Owner: `#{self.manifest.expansion_ledger.owner_issue}` | "
                f"First-four gate: `#{self.manifest.expansion_ledger.first_four_gate_issue}` | "
                f"Separate historical finance: `{self.manifest.expansion_ledger.separate_historical_issues}`",
                "",
                "| ID | Family | Batch | Status | Next gate | Issue |",
                "| --- | --- | --- | --- | --- | --- |",
            ]
        )
        for rec in self.manifest.expansion_ledger.families:
            lines.append(
                f"| `{rec.family_id}` | {rec.name} | `{rec.batch}` | "
                f"`{rec.implementation_status}` | {rec.next_gate} | `#{rec.issue_number}` |"
            )
        return "\n".join(lines) + "\n"


def compute_mathematical_identity(
    manifest: TrajectoryManifest,
    outcomes: tuple[FamilyOutcome, ...],
) -> Fingerprint:
    """Compute a deterministic fingerprint over manifest and mathematical outcomes.

    Wall-clock ``elapsed_ns`` and host environment metadata are excluded so
    independent reruns on different machines preserve identical mathematical
    identities when all decisions, oracles and accounting match.

    Parameters
    ----------
    manifest : TrajectoryManifest
        Frozen benchmark manifest.
    outcomes : tuple of FamilyOutcome
        Ordered per-family results.

    Returns
    -------
    Fingerprint
        SHA-256 content digest prefixed with ``sha256:``.
    """
    stripped_outcomes = []
    for item in outcomes:
        data = item.model_dump(mode="json")
        data.pop("elapsed_ns", None)
        stripped_outcomes.append(data)
    payload = {
        "schema_version": 1,
        "manifest": manifest.model_dump(mode="json"),
        "family_outcomes": stripped_outcomes,
    }
    return fingerprint(canonical_json(payload))
