"""Bounded cross-domain trajectory benchmark runner, checkpoint resume and publication."""

from __future__ import annotations

from datetime import UTC, datetime
from fractions import Fraction
from pathlib import Path
from typing import Literal

from coleman.artifacts import ArtifactWriter
from coleman.benchmarks.report import BenchmarkEnvironment, collect_environment
from coleman.benchmarks.trajectory.contracts import (
    BanditCaseSpec,
    FairDrawCaseSpec,
    FamilyKind,
    FamilyOutcome,
    QualificationStatuses,
    ReportStatus,
    TrajectoryAttemptFailure,
    TrajectoryCheckpoint,
    TrajectoryManifest,
    TrajectoryReport,
    WorkAccounting,
    compute_mathematical_identity,
)
from coleman.benchmarks.trajectory.families import (
    run_acquisition_family,
    run_bandit_family,
    run_fair_iid_family,
    run_portfolio_family,
    run_tcpci_family,
)
from coleman.benchmarks.trajectory.ledger import default_expansion_ledger


class TrajectoryRunError(RuntimeError):
    """Carry a typed failed or interrupted trajectory report alongside its cause.

    Attributes
    ----------
    report : TrajectoryReport
        Immutable failed or partial report preserving verified prefixes and
        failed-attempt history.
    """

    def __init__(self, message: str, report: TrajectoryReport) -> None:
        """Bind a descriptive error message to its immutable trajectory report.

        Parameters
        ----------
        message : str
            Human-readable failure or interruption description.
        report : TrajectoryReport
            Immutable failed or partial trajectory report with retained history.
        """
        super().__init__(message)
        self.report = report


def default_trajectory_manifest() -> TrajectoryManifest:
    """Return the frozen default v5.0 cross-domain trajectory benchmark manifest.

    Includes all six required execution families (TCPCI, synthetic portfolio,
    resource/subset acquisition, stationary UCB1, 32-round symmetric-reversal
    sampled Exp3 and the 4-symbol/3-round fair-IID negative control) plus the
    exact 18-family continuing v5.x status ledger.

    Returns
    -------
    TrajectoryManifest
        Validated version-1 cross-domain benchmark manifest.
    """
    return TrajectoryManifest(
        schema_version=1,
        stationary_ucb1=BanditCaseSpec(
            case_id="stationary-ucb1",
            family="stationary_ucb1",
            worlds=20,
            rounds=32,
            arm_ids=("arm-a", "arm-b"),
            first_half_means=(Fraction(3, 4), Fraction(1, 4)),
            second_half_means=(Fraction(3, 4), Fraction(1, 4)),
            exp3_gamma=None,
            source_seed=101,
            policy_seed=202,
            replay_coordinate=1,
        ),
        reversal_exp3=BanditCaseSpec(
            case_id="reversal-exp3",
            family="reversal_exp3",
            worlds=20,
            rounds=32,
            arm_ids=("arm-a", "arm-b"),
            first_half_means=(Fraction(3, 4), Fraction(1, 4)),
            second_half_means=(Fraction(1, 4), Fraction(3, 4)),
            exp3_gamma=Fraction(1, 5),
            source_seed=103,
            policy_seed=204,
            replay_coordinate=2,
        ),
        fair_draw=FairDrawCaseSpec(
            case_id="fair-iid-negative-control-v1",
            symbols=4,
            rounds=3,
            ticket_price=Fraction(1, 4),
            hit_payout=Fraction(1),
            matched_ticket_budgets=(1, 2, 3),
            observed_worlds=16,
            source_seed=303,
            policy_seed=404,
        ),
        expansion_ledger=default_expansion_ledger(),
    )


def _dimension_status(failed: bool, status: ReportStatus) -> Literal["passed", "failed", "unverified"]:
    """Resolve one qualification dimension without nested conditional expressions."""
    if failed:
        return "failed"
    if status == "complete":
        return "passed"
    return "unverified"


def _aggregate_statuses(outcomes: tuple[FamilyOutcome, ...], status: ReportStatus) -> QualificationStatuses:
    """Aggregate per-family statuses without collapsing dimensions or upgrading efficacy."""
    if not outcomes:
        return QualificationStatuses(
            mechanics="unverified",
            compatibility="unverified",
            operational="failed" if status == "failed" else "unverified",
            empirical_efficacy="not_qualified",
        )
    mech = _dimension_status(any(o.statuses.mechanics == "failed" for o in outcomes), status)
    compat = _dimension_status(any(o.statuses.compatibility == "failed" for o in outcomes), status)
    oper = _dimension_status(status == "failed" or any(o.statuses.operational == "failed" for o in outcomes), status)
    return QualificationStatuses(
        mechanics=mech,
        compatibility=compat,
        operational=oper,
        empirical_efficacy="not_qualified",
    )


def _execute_family(family: FamilyKind, manifest: TrajectoryManifest) -> FamilyOutcome:
    """Dispatch one declared execution family to its real-component runner."""
    if family == "tcpci":
        return run_tcpci_family()
    if family == "synthetic_portfolio":
        return run_portfolio_family()
    if family == "resource_acquisition":
        return run_acquisition_family()
    if family == "stationary_ucb1":
        return run_bandit_family(manifest.stationary_ucb1)
    if family == "reversal_exp3":
        return run_bandit_family(manifest.reversal_exp3)
    if family == "fair_iid_negative_control":
        return run_fair_iid_family(manifest.fair_draw)
    raise ValueError(f"Unsupported trajectory benchmark family: {family}")


def _restore_checkpoint(
    checkpoint: TrajectoryCheckpoint | None,
    manifest: TrajectoryManifest,
    environment: BenchmarkEnvironment,
) -> tuple[list[FamilyOutcome], list[TrajectoryAttemptFailure], WorkAccounting]:
    """Validate and unpack an optional resumable checkpoint prefix."""
    outcomes: list[FamilyOutcome] = []
    failures: list[TrajectoryAttemptFailure] = []
    total_work = WorkAccounting()
    if checkpoint is None:
        return outcomes, failures, total_work
    checked_cp = TrajectoryCheckpoint.model_validate(checkpoint)
    if checked_cp.manifest.fingerprint != manifest.fingerprint:
        raise ValueError("Checkpoint manifest does not match requested trajectory manifest")
    if checked_cp.environment != environment:
        raise ValueError("Checkpoint environment does not match current execution environment")
    outcomes.extend(checked_cp.completed_families)
    failures.extend(checked_cp.prior_failures)
    for item in (*outcomes, *failures):
        total_work = total_work.add(item.work)
    return outcomes, failures, total_work


def _build_failed_report(
    manifest: TrajectoryManifest,
    environment: BenchmarkEnvironment,
    outcomes: list[FamilyOutcome],
    failures: list[TrajectoryAttemptFailure],
    total_work: WorkAccounting,
    family: FamilyKind,
    exc: Exception,
) -> TrajectoryReport:
    """Build an immutable failed TrajectoryReport retaining verified prefix and attempt history."""
    reason = " ".join(f"{type(exc).__name__}: {exc}".split())[:240].rstrip()
    updated_failures = (
        *failures,
        TrajectoryAttemptFailure(
            attempt_index=len(failures),
            family=family,
            reason=reason,
            recorded_at=datetime.now(UTC),
            work=WorkAccounting(),
        ),
    )
    failed_outcomes = tuple(outcomes)
    return TrajectoryReport(
        schema_version=1,
        status="failed",
        manifest=manifest,
        environment=environment,
        overall_statuses=_aggregate_statuses(failed_outcomes, "failed"),
        total_work=total_work,
        family_outcomes=failed_outcomes,
        prior_failures=updated_failures,
        mathematical_identity=compute_mathematical_identity(manifest, failed_outcomes),
    )


def run_trajectory_benchmarks(
    manifest: TrajectoryManifest | None = None,
    *,
    environment: BenchmarkEnvironment | None = None,
    checkpoint: TrajectoryCheckpoint | None = None,
    max_new_families: int | None = None,
) -> TrajectoryReport:
    """Execute or resume a bounded cross-domain trajectory benchmark suite.

    Parameters
    ----------
    manifest : TrajectoryManifest or None, optional
        Frozen benchmark manifest; defaults to ``default_trajectory_manifest()``.
    environment : BenchmarkEnvironment or None, optional
        Captured runtime metadata; collected fresh when omitted.
    checkpoint : TrajectoryCheckpoint or None, optional
        Optional verified prefix checkpoint to resume without re-running completed families.
    max_new_families : int or None, optional
        Optional cap on new families executed in this call (useful for staged
        checkpoint/resume verification).

    Returns
    -------
    TrajectoryReport
        Immutable version-1 report with orthogonal statuses, work accounting,
        mathematical identity and 18-family continuing ledger snapshot.

    Raises
    ------
    ValueError
        Manifest/checkpoint/environment mismatch or invalid ``max_new_families``.
    TrajectoryRunError
        When an underlying family raises an unexpected error or exceeds the
        declared work budget, carrying the partial/failed report with history.
    """
    checked_manifest = (
        default_trajectory_manifest() if manifest is None else TrajectoryManifest.model_validate(manifest)
    )
    checked_env = collect_environment() if environment is None else BenchmarkEnvironment.model_validate(environment)
    if max_new_families is not None and (isinstance(max_new_families, bool) or max_new_families < 0):
        raise ValueError("max_new_families must be a nonnegative integer or None")

    outcomes, failures, total_work = _restore_checkpoint(checkpoint, checked_manifest, checked_env)
    remaining = checked_manifest.families[len(outcomes) :]
    if max_new_families is not None:
        remaining = remaining[:max_new_families]

    for family in remaining:
        try:
            outcome = _execute_family(family, checked_manifest)
            candidate_work = total_work.add(outcome.work)
            if not candidate_work.within(checked_manifest.work_budget):
                raise ValueError(f"Family {family} exceeded declared manifest work_budget")
        except Exception as exc:
            failed_report = _build_failed_report(
                checked_manifest, checked_env, outcomes, failures, total_work, family, exc
            )
            raise TrajectoryRunError(f"Trajectory benchmark family {family} failed: {exc}", failed_report) from exc
        outcomes.append(outcome)
        total_work = candidate_work

    final_outcomes = tuple(outcomes)
    status: ReportStatus = "complete" if len(final_outcomes) == len(checked_manifest.families) else "partial"
    return TrajectoryReport(
        schema_version=1,
        status=status,
        manifest=checked_manifest,
        environment=checked_env,
        overall_statuses=_aggregate_statuses(final_outcomes, status),
        total_work=total_work,
        family_outcomes=final_outcomes,
        prior_failures=tuple(failures),
        mathematical_identity=compute_mathematical_identity(checked_manifest, final_outcomes),
    )


def publish_trajectory_report(
    report: TrajectoryReport,
    writer: ArtifactWriter,
    *,
    max_output_bytes: int | None = None,
) -> Path:
    """Publish a cross-domain trajectory report idempotently via ``ArtifactWriter``.

    Markdown is written first; complete JSON is written last as publication
    authority. Identical concurrent writes are idempotent; conflicting bytes
    are rejected.

    Parameters
    ----------
    report : TrajectoryReport
        Validated version-1 trajectory report.
    writer : ArtifactWriter
        Existing immutable native artifact writer.
    max_output_bytes : int or None, optional
        Optional combined UTF-8 byte ceiling; defaults to
        ``report.manifest.work_budget.max_artifact_bytes``.

    Returns
    -------
    Path
        Path to the published authoritative JSON report file.
    """
    checked = TrajectoryReport.model_validate(report)
    limit = checked.manifest.work_budget.max_artifact_bytes if max_output_bytes is None else max_output_bytes
    if isinstance(limit, bool) or not isinstance(limit, int) or not 0 <= limit <= 67108864:
        raise ValueError("Trajectory report byte limit must be an integer from 0 through 64 MiB")
    payload, human = checked.to_json(), checked.markdown()
    if len(payload.encode("utf-8")) + len(human.encode("utf-8")) > limit:
        raise ValueError("Trajectory report exceeds its declared output byte limit")
    root = writer.run_root / "trajectory-benchmark-reports"
    if root.is_symlink():
        raise ValueError("Trajectory report directory must not be a symlink")
    digest = checked.fingerprint.removeprefix("sha256:")
    path = root / f"{digest}.json"
    writer.write_immutable(root / f"{digest}.md", human)
    writer.write_immutable(path, payload)
    return path
