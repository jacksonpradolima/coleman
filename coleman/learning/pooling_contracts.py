"""Versioned contracts for pooled, separate and partially pooled task learning.

Preserves explicit task, source-event, dependency-group, outcome-scale, horizon
and task-preference identities without silently pooling incompatible units or
task-specific utilities. No I/O, clock, RNG or optional backend is accessed.
"""

from __future__ import annotations

from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from coleman.core.actions import Weight
from coleman.core.base import CoreContract, CoreImmutable
from coleman.core.identity import Reference, ordered_references
from coleman.core.numeric import Binary64, Scalar
from coleman.core.primitives import Fingerprint, Identifier
from coleman.core.temporal import Timestamp
from coleman.core.units import UnitSemantics
from coleman.objectives.bindings import DefinitionLineage
from coleman.objectives.preferences import InitialPrior, has_full_support

PoolingMode = Literal["separate", "pooled", "partially_pooled"]
TaskRole = Literal["train", "held_out"]
MAX_TASKS = 256
MAX_MEMBERS = 256
MAX_EVENTS = 65_536
Count = Annotated[int, Field(strict=True, ge=0, le=MAX_EVENTS)]


def _member_keys(members: tuple[Reference, ...]) -> tuple[tuple[str, str], ...]:
    """Return canonical (id, version) tuples for ordered members."""
    return tuple((m.id, m.version) for m in members)


class TaskSchema(CoreContract):
    """Declare one task's explicit outcome semantics, horizon, preference and prior.

    Attributes
    ----------
    task : Reference
        Stable versioned logical task identifier.
    outcome_semantics : UnitSemantics
        Exact unit and semantic meaning of the task's bounded ``[0, 1]`` losses.
    horizon : Reference
        Declared feedback/evaluation horizon for this task.
    preference : Reference
        Task-specific utility or holdings identity; never silently pooled.
    prior : InitialPrior
        Full-support initial expert prior owned by this task.
    """

    task: Reference
    outcome_semantics: UnitSemantics
    horizon: Reference
    preference: Reference
    prior: InitialPrior

    @model_validator(mode="after")
    def _validate_prior(self) -> Self:
        """Require a strictly positive full-support prior for Hedge updates."""
        if not has_full_support(self.prior):
            raise ValueError("Task prior must have strictly positive full support over all declared members")
        return self


class HierarchicalPoolingConfig(CoreContract):
    """Freeze one multi-task pooling parameterization and comparability boundary.

    Attributes
    ----------
    reference : Reference
        Stable versioned configuration identifier.
    lineage : DefinitionLineage
        Explicit provenance metadata for this pooling definition.
    mode : {'separate', 'pooled', 'partially_pooled'}
        Explicit parameter-sharing regime.
    members : tuple of Reference
        Ordered unique expert/action identifiers shared across the task family.
    learning_rate : float
        Positive Hedge learning rate ``eta > 0``.
    shrinkage : float
        Non-negative hierarchical prior strength ``tau >= 0``. Must be ``0.0``
        when ``mode == 'separate'``.
    shared_outcome_semantics : UnitSemantics or None
        Required common loss unit/meaning when pooling is enabled.
    shared_horizon : Reference or None
        Required common evaluation horizon when pooling is enabled.
    deduplicate_shared_events : bool, optional
        When True (default), repeated views of the same ``source_event`` across
        tasks are counted once in the shared sufficient statistic.
    tasks : tuple of TaskSchema
        Non-empty unique per-task schemas and priors.

    Raises
    ------
    ValueError
        If ``mode`` enables pooling while any task has incompatible outcome
        semantics or horizon, if ``separate`` has non-zero shrinkage, or if
        task priors disagree with ``members``.
    """

    reference: Reference
    lineage: DefinitionLineage
    mode: PoolingMode
    members: Annotated[tuple[Reference, ...], Field(min_length=2, max_length=MAX_MEMBERS)]
    learning_rate: Annotated[Binary64, Field(gt=0, le=1e6)]
    shrinkage: Annotated[Binary64, Field(ge=0, le=1e6)]
    shared_outcome_semantics: UnitSemantics | None
    shared_horizon: Reference | None
    deduplicate_shared_events: Annotated[bool, Field(strict=True)] = True
    tasks: Annotated[tuple[TaskSchema, ...], Field(min_length=1, max_length=MAX_TASKS)]

    @model_validator(mode="after")
    def _validate_boundary(self) -> Self:
        """Enforce member uniqueness, task uniqueness and scale/horizon compatibility."""
        ordered_references(self.members)
        ordered_references(tuple(item.task for item in self.tasks))
        expected_members = _member_keys(self.members)
        for schema in self.tasks:
            prior_members = _member_keys(tuple(w.member for w in schema.prior.weights))
            if prior_members != expected_members:
                raise ValueError("Task prior members must match the exact ordered pooling members")
        if self.mode == "separate":
            if self.shrinkage != 0.0:
                raise ValueError("Separate mode requires shrinkage == 0.0")
            return self
        if self.shared_outcome_semantics is None or self.shared_horizon is None:
            raise ValueError("Pooled and partially pooled modes require shared outcome semantics and horizon")
        for schema in self.tasks:
            if schema.outcome_semantics != self.shared_outcome_semantics or schema.horizon != self.shared_horizon:
                raise ValueError("Incompatible task outcome semantics or horizon cannot be pooled without mapping")
        return self

    def task_schema(self, task: Reference) -> TaskSchema:
        """Return the declared schema for one registered task.

        Parameters
        ----------
        task : Reference
            Versioned task identifier.

        Returns
        -------
        TaskSchema
            Matching task schema, including its task-owned preference and prior.

        Raises
        ------
        ValueError
            If ``task`` is not registered in this configuration.
        """
        for schema in self.tasks:
            if schema.task == task:
                return schema
        raise ValueError(f"Unknown pooling task: {task.id}@{task.version}")


class TaskObservation(CoreContract):
    """One causal multi-expert loss observation bound to task, event and group identities.

    Attributes
    ----------
    task : Reference
        Target task receiving this observation.
    source_event : Reference
        Underlying real-world event identity; repeated views of the same event
        do not inflate independent evidence counts.
    dependency_group : Reference
        Cluster/dependency-group identity for correlated observations.
    observed_at : Timestamp
        Explicit timezone-aware observation timestamp for chronological replay.
    outcome_semantics : UnitSemantics
        Declared unit and semantic meaning of the observed losses.
    horizon : Reference
        Declared feedback horizon of this observation.
    preference : Reference
        Task-specific utility/holdings identity; must match the task's declared
        preference.
    losses : tuple of Scalar
        Ordered per-expert ``[0, 1]`` losses or explicit missingness
        (``unavailable``, ``unknown``, ``not_applicable`` with ``value=None``).
    """

    task: Reference
    source_event: Reference
    dependency_group: Reference
    observed_at: Timestamp
    outcome_semantics: UnitSemantics
    horizon: Reference
    preference: Reference
    losses: Annotated[tuple[Scalar, ...], Field(min_length=2, max_length=MAX_MEMBERS)]

    @model_validator(mode="after")
    def _validate_losses(self) -> Self:
        """Require bounded [0, 1] loss scalars matching outcome_semantics with explicit missingness."""
        for scalar in self.losses:
            if scalar.spec.role != "loss":
                raise ValueError("TaskObservation scalars must have role='loss'")
            if scalar.spec.semantics != self.outcome_semantics:
                raise ValueError("TaskObservation scalar semantics must match observation outcome_semantics")
            if scalar.status == "observed":
                if scalar.value is None or not 0.0 <= scalar.value <= 1.0:
                    raise ValueError("Observed task losses must lie in [0, 1]")
            elif scalar.value is not None:
                raise ValueError("Missing/unavailable task losses must carry value=None")
        return self


class TaskSufficientStats(CoreImmutable):
    """Explicit task-owned sufficient statistics for one task.

    Attributes
    ----------
    task : Reference
        Task identifier owning these statistics.
    cumulative_losses : tuple of float
        Per-expert cumulative observed losses for this task.
    observation_counts : tuple of int
        Per-expert count of observed (non-missing) losses for this task.
    seen_events : tuple of str
        Ordered canonical ``source_event`` keys already applied to this task.
    """

    task: Reference
    cumulative_losses: Annotated[tuple[Binary64, ...], Field(min_length=2, max_length=MAX_MEMBERS)]
    observation_counts: Annotated[tuple[Count, ...], Field(min_length=2, max_length=MAX_MEMBERS)]
    seen_events: Annotated[tuple[Identifier, ...], Field(max_length=MAX_EVENTS)]


class SharedSufficientStats(CoreImmutable):
    """Explicit shared pool sufficient statistics and independent evidence counters.

    Attributes
    ----------
    cumulative_losses : tuple of float
        Shared per-expert cumulative losses across deduplicated source events.
    observation_counts : tuple of int
        Shared per-expert count of observed (non-missing) entries.
    seen_events : tuple of str
        Unique canonical ``source_event`` keys observed across all tasks.
    dependency_groups : tuple of str
        Unique canonical ``dependency_group`` keys observed across all tasks.
    """

    cumulative_losses: Annotated[tuple[Binary64, ...], Field(min_length=2, max_length=MAX_MEMBERS)]
    observation_counts: Annotated[tuple[Count, ...], Field(min_length=2, max_length=MAX_MEMBERS)]
    seen_events: Annotated[tuple[Identifier, ...], Field(max_length=MAX_EVENTS)]
    dependency_groups: Annotated[tuple[Identifier, ...], Field(max_length=MAX_EVENTS)]


class PoolingStatePayload(CoreContract):
    """Complete serializable state payload for ``HierarchicalHedgeOwner``.

    Attributes
    ----------
    config : HierarchicalPoolingConfig
        Fixed immutable pooling configuration.
    shared : SharedSufficientStats
        Shared pool statistics and independent evidence sets.
    tasks : tuple of TaskSufficientStats
        Per-task sufficient statistics in ``config.tasks`` order.
    total_observations : int
        Total accepted task-observation calls across all tasks.
    """

    config: HierarchicalPoolingConfig
    shared: SharedSufficientStats
    tasks: Annotated[tuple[TaskSufficientStats, ...], Field(min_length=1, max_length=MAX_TASKS)]
    total_observations: Count

    @model_validator(mode="after")
    def _validate_dimensions(self) -> Self:
        """Keep shared and task statistic dimensions aligned with config."""
        width = len(self.config.members)
        if len(self.shared.cumulative_losses) != width or len(self.shared.observation_counts) != width:
            raise ValueError("Shared sufficient statistics width differs from configured members")
        if tuple(item.task for item in self.tasks) != tuple(item.task for item in self.config.tasks):
            raise ValueError("Task sufficient statistics must match configured tasks in order")
        for row in self.tasks:
            if len(row.cumulative_losses) != width or len(row.observation_counts) != width:
                raise ValueError("Task sufficient statistics width differs from configured members")
        return self


class PoolingDecision(CoreContract):
    """Inspectable expert-mixture decision for one task under an explicit pooling regime.

    Attributes
    ----------
    task : Reference
        Task for which weights were computed.
    mode : {'separate', 'pooled', 'partially_pooled'}
        Active pooling regime.
    shrinkage : float
        Configured hierarchical prior strength ``tau``.
    preference : Reference
        Task-owned preference identity preserved without pooling.
    weights : tuple of Weight
        Simplex expert weights summing to 1.
    effective_shrinkage_ratio : float
        Actual task shrinkage weight ``tau / (n_task + tau)`` in ``[0, 1]``
        (``0.0`` for separate, ``1.0`` for pooled or cold-start partial pooling).
    contributing_event_count : int
        Number of unique ``source_event`` records that can affect this task.
    state_fingerprint : str
        Deterministic SHA-256 fingerprint of the producing state.
    """

    task: Reference
    mode: PoolingMode
    shrinkage: Annotated[Binary64, Field(ge=0, le=1e6)]
    preference: Reference
    weights: Annotated[tuple[Weight, ...], Field(min_length=2, max_length=MAX_MEMBERS)]
    effective_shrinkage_ratio: Annotated[Binary64, Field(ge=0, le=1)]
    contributing_event_count: Count
    state_fingerprint: Fingerprint


class PoolingEvaluationProtocol(CoreContract):
    """Pre-outcome evaluation protocol fixing tasks, cutoff, shrinkage grid and harm caps.

    Attributes
    ----------
    reference : Reference
        Stable versioned protocol identifier.
    candidate_shrinkages : tuple of float
        Non-empty unique non-negative shrinkage candidates (must include ``0.0``).
    training_tasks : tuple of Reference
        Tasks eligible for fitting pooling strength ``tau``.
    held_out_tasks : tuple of Reference
        Disjoint tasks held out for cold-start and negative-transfer evaluation.
    training_cutoff : Timestamp
        Strict upper timestamp bound for fitting ``tau`` on ``training_tasks``.
    max_task_harm : float
        Maximum tolerated per-task mean loss degradation relative to ``separate``
        before rejecting pooling and falling back to ``separate``.
    min_independent_events : int
        Minimum unique ``source_event`` count required to admit pooled transfer.
    """

    reference: Reference
    candidate_shrinkages: Annotated[tuple[Binary64, ...], Field(min_length=1, max_length=64)]
    training_tasks: Annotated[tuple[Reference, ...], Field(min_length=1, max_length=MAX_TASKS)]
    held_out_tasks: Annotated[tuple[Reference, ...], Field(min_length=1, max_length=MAX_TASKS)]
    training_cutoff: Timestamp
    max_task_harm: Annotated[Binary64, Field(ge=0, le=1)]
    min_independent_events: Annotated[int, Field(strict=True, ge=1, le=MAX_EVENTS)]

    @model_validator(mode="after")
    def _validate_protocol(self) -> Self:
        """Require disjoint train/held-out tasks and non-negative shrinkage grid including 0.0."""
        ordered_references(self.training_tasks)
        ordered_references(self.held_out_tasks)
        train_ids = {(t.id, t.version) for t in self.training_tasks}
        held_ids = {(t.id, t.version) for t in self.held_out_tasks}
        if train_ids & held_ids:
            raise ValueError("Training tasks and held-out tasks must be strictly disjoint")
        if any(val < 0.0 for val in self.candidate_shrinkages):
            raise ValueError("Candidate shrinkages must be non-negative")
        if 0.0 not in self.candidate_shrinkages:
            raise ValueError("Candidate shrinkages must include 0.0 (separate baseline)")
        if len(set(self.candidate_shrinkages)) != len(self.candidate_shrinkages):
            raise ValueError("Candidate shrinkages must be unique")
        return self


class TaskEvaluationSummary(CoreImmutable):
    """Per-task chronological replay loss and harm relative to ``separate``.

    Attributes
    ----------
    task : Reference
        Evaluated task identifier.
    role : {'train', 'held_out'}
        Whether this task belonged to the training or held-out split.
    observation_count : int
        Number of evaluated observations for this task.
    mean_loss : float or None
        Mean realized expected loss, or ``None`` if zero observations.
    harm_vs_separate : float or None
        ``mean_loss - separate_mean_loss`` (positive indicates negative transfer).
    """

    task: Reference
    role: TaskRole
    observation_count: Count
    mean_loss: Binary64 | None
    harm_vs_separate: Binary64 | None


class ModeEvaluationSummary(CoreImmutable):
    """Aggregate, held-out and worst-task harm summary for one pooling mode.

    Attributes
    ----------
    mode : {'separate', 'pooled', 'partially_pooled'}
        Evaluated pooling regime.
    shrinkage : float
        Active shrinkage parameter ``tau`` used for this evaluation.
    aggregate_mean_loss : float or None
        Mean loss across all evaluated observations.
    held_out_mean_loss : float or None
        Mean loss across ``held_out_tasks`` observations.
    worst_task_harm : float or None
        Maximum ``harm_vs_separate`` across all evaluated tasks.
    harm_exceeded : bool
        True when ``worst_task_harm`` exceeds ``protocol.max_task_harm``.
    per_task : tuple of TaskEvaluationSummary
        Per-task breakdown preserving negative transfer visibility.
    """

    mode: PoolingMode
    shrinkage: Annotated[Binary64, Field(ge=0, le=1e6)]
    aggregate_mean_loss: Binary64 | None
    held_out_mean_loss: Binary64 | None
    worst_task_harm: Binary64 | None
    harm_exceeded: Annotated[bool, Field(strict=True)]
    per_task: Annotated[tuple[TaskEvaluationSummary, ...], Field(min_length=1, max_length=MAX_TASKS)]


class PoolingEvaluationReport(CoreContract):
    """Reproducible comparison of separate, pooled and partially pooled modes.

    Attributes
    ----------
    protocol_fingerprint : str
        SHA-256 fingerprint of the pre-outcome ``PoolingEvaluationProtocol``.
    selected_shrinkage : float
        Shrinkage parameter fitted strictly on eligible training tasks/times.
    selected_mode : {'separate', 'pooled', 'partially_pooled'}
        Admitted mode after enforcing per-task harm and evidence gates.
    selection_reason : str
        Explicit explanation for selection or conservative fallback to separate.
    independent_source_events : int
        Count of unique ``source_event`` records across all observations.
    independent_dependency_groups : int
        Count of unique ``dependency_group`` records across all observations.
    total_observations : int
        Total task observations replayed (may exceed independent events).
    summaries : tuple of ModeEvaluationSummary
        Exact summaries for ``separate``, ``pooled``, and ``partially_pooled``.
    """

    protocol_fingerprint: Fingerprint
    selected_shrinkage: Annotated[Binary64, Field(ge=0, le=1e6)]
    selected_mode: PoolingMode
    selection_reason: Annotated[str, Field(strict=True, min_length=1, max_length=512)]
    independent_source_events: Count
    independent_dependency_groups: Count
    total_observations: Count
    summaries: Annotated[tuple[ModeEvaluationSummary, ...], Field(min_length=3, max_length=3)]
