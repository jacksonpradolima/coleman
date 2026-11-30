"""Pooled, separate and partially pooled Hedge task learning with causal evaluation.

Implements explicit state ownership for multi-task expert mixtures:
- ``separate``: each task updates solely from its own observations (``tau = 0``).
- ``pooled``: all tasks share deduplicated pooled cumulative losses while
  preserving each task's own prior and preference identity.
- ``partially_pooled``: regularized shared-plus-task scores
  ``S_t(m) = L_t(m) + tau * mean_shared(m)`` where ``tau >= 0`` is fitted
  strictly on eligible training tasks and timestamps before held-out replay.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from coleman.core.actions import Weight
from coleman.core.identity import Reference
from coleman.core.primitives import fingerprint
from coleman.learning.pooling_contracts import (
    HierarchicalPoolingConfig,
    ModeEvaluationSummary,
    PoolingDecision,
    PoolingEvaluationProtocol,
    PoolingEvaluationReport,
    PoolingMode,
    PoolingStatePayload,
    SharedSufficientStats,
    TaskEvaluationSummary,
    TaskObservation,
    TaskRole,
    TaskSufficientStats,
)
from coleman.objectives.bindings import DefinitionBinding
from coleman.state.contracts import AlgorithmState, StateBinding

POOLING_CODEC = Reference(id="hierarchical-hedge-pooling-state", version="1")
POOLING_IMPLEMENTATION = DefinitionBinding(
    reference=Reference(id="hierarchical-hedge-pooling", version="1"),
    definition_fingerprint=fingerprint(
        {
            "family": "bounded-loss-hedge-hierarchical-pooling",
            "modes": ["separate", "pooled", "partially_pooled"],
            "score_law": "S_t(m) = L_t(m) + tau * mean_shared(m)",
            "weights_law": "w_t(m) propto pi_t(m) * exp(-eta * S_t(m))",
            "missingness": "skip_unobserved_expert_without_zero_imputation",
            "event_deduplication": "unique_source_event_shared_pool",
        }
    ),
)


def _event_key(ref: Reference) -> str:
    """Return canonical stable string key for a versioned Reference."""
    return f"{ref.id}@{ref.version}"


def _softmax_weights(
    members: tuple[Reference, ...],
    prior_values: tuple[float, ...],
    scores: tuple[float, ...],
    learning_rate: float,
) -> tuple[Weight, ...]:
    """Compute numerically stable Hedge simplex weights via log-sum-exp."""
    log_unnorm = [math.log(pi) - learning_rate * score for pi, score in zip(prior_values, scores, strict=True)]
    peak = max(log_unnorm)
    raw = [math.exp(val - peak) for val in log_unnorm]
    total = math.fsum(raw)
    if not math.isfinite(total) or total <= 0.0:
        raise ValueError("Hierarchical Hedge normalization underflowed or became nonfinite")
    normalized = [val / total for val in raw]
    return tuple(Weight(member=m, value=w) for m, w in zip(members, normalized, strict=True))


def _effective_scores(
    mode: PoolingMode,
    shrinkage: float,
    task_stats: TaskSufficientStats,
    shared_stats: SharedSufficientStats,
) -> tuple[tuple[float, ...], float]:
    """Compute per-expert effective cumulative scores and effective shrinkage ratio."""
    if mode == "separate":
        return tuple(task_stats.cumulative_losses), 0.0
    if mode == "pooled":
        return tuple(shared_stats.cumulative_losses), 1.0
    n_task = len(task_stats.seen_events)
    shared_means = tuple(
        (loss / count) if count > 0 else 0.0
        for loss, count in zip(shared_stats.cumulative_losses, shared_stats.observation_counts, strict=True)
    )
    scores = tuple(
        task_loss + shrinkage * shared_mean
        for task_loss, shared_mean in zip(task_stats.cumulative_losses, shared_means, strict=True)
    )
    ratio = (shrinkage / (n_task + shrinkage)) if (n_task + shrinkage) > 0.0 else 0.0
    return scores, ratio


def _accumulate_stats(
    prev_losses: tuple[float, ...],
    prev_counts: tuple[int, ...],
    obs: TaskObservation,
) -> tuple[tuple[float, ...], tuple[int, ...]]:
    """Accumulate observed [0, 1] losses while skipping missing entries without zero imputation."""
    new_losses = tuple(
        math.fsum((prev_l, s.value)) if s.status == "observed" and s.value is not None else prev_l
        for prev_l, s in zip(prev_losses, obs.losses, strict=True)
    )
    new_counts = tuple(
        prev_c + (1 if s.status == "observed" and s.value is not None else 0)
        for prev_c, s in zip(prev_counts, obs.losses, strict=True)
    )
    return new_losses, new_counts


class HierarchicalHedgeOwner:
    """Own explicit shared and per-task sufficient statistics for Hedge pooling.

    Parameters
    ----------
    config : HierarchicalPoolingConfig
        Fixed immutable pooling mode, members, task schemas and scale/horizon
        comparability boundary.
    owner : Reference
        Stable caller-owned component identity included in exported state.

    Notes
    -----
    Direct ``observe`` calls are atomic: rejected observations leave all state
    unchanged. Repeated views of the same ``(task, source_event)`` are rejected
    to preserve exact per-task event ownership; repeated views of the same
    ``source_event`` across different tasks update each task while counting once
    in ``independent_source_events`` and (when ``deduplicate_shared_events`` is
    True) once in the shared sufficient statistics.
    """

    def __init__(self, config: HierarchicalPoolingConfig, *, owner: Reference) -> None:
        """Initialize zeroed shared and per-task sufficient statistics.

        Parameters
        ----------
        config : HierarchicalPoolingConfig
            Validated pooling configuration.
        owner : Reference
            Stable logical owner identity.
        """
        checked = HierarchicalPoolingConfig.model_validate(config)
        width = len(checked.members)
        zeros_f = (0.0,) * width
        zeros_i = (0,) * width
        binding = StateBinding(
            owner=Reference.model_validate(owner),
            implementation=POOLING_IMPLEMENTATION,
            state_codec=POOLING_CODEC,
            configuration_fingerprint=checked.fingerprint,
        )
        payload = PoolingStatePayload(
            schema_version=1,
            config=checked,
            shared=SharedSufficientStats(
                cumulative_losses=zeros_f,
                observation_counts=zeros_i,
                seen_events=(),
                dependency_groups=(),
            ),
            tasks=tuple(
                TaskSufficientStats(
                    task=schema.task,
                    cumulative_losses=zeros_f,
                    observation_counts=zeros_i,
                    seen_events=(),
                )
                for schema in checked.tasks
            ),
            total_observations=0,
        )
        self._state = AlgorithmState[PoolingStatePayload](schema_version=1, binding=binding, payload=payload)

    @property
    def config(self) -> HierarchicalPoolingConfig:
        """Return the immutable pooling configuration.

        Returns
        -------
        HierarchicalPoolingConfig
            Active pooling configuration.
        """
        return self._state.payload.config

    @property
    def binding(self) -> StateBinding:
        """Return the exact state binding for checkpoint verification.

        Returns
        -------
        StateBinding
            Owner, implementation, codec and configuration fingerprint.
        """
        return self._state.binding

    @property
    def independent_source_events(self) -> int:
        """Return the count of unique source events observed across all tasks.

        Returns
        -------
        int
            Unique ``source_event`` count.
        """
        return len(self._state.payload.shared.seen_events)

    @property
    def independent_dependency_groups(self) -> int:
        """Return the count of unique dependency groups observed across all tasks.

        Returns
        -------
        int
            Unique ``dependency_group`` count.
        """
        return len(self._state.payload.shared.dependency_groups)

    @property
    def total_observations(self) -> int:
        """Return total accepted task-observation calls across all tasks.

        Returns
        -------
        int
            Total accepted task observations.
        """
        return self._state.payload.total_observations

    def _task_index(self, task: Reference) -> int:
        """Return positional index for a registered task."""
        for idx, schema in enumerate(self.config.tasks):
            if schema.task == task:
                return idx
        raise ValueError(f"Unknown pooling task: {task.id}@{task.version}")

    def contributing_events(self, task: Reference) -> frozenset[str]:
        """Return the exact set of source-event keys that can affect ``task``.

        Parameters
        ----------
        task : Reference
            Registered task identifier.

        Returns
        -------
        frozenset of str
            In ``separate`` mode, only ``task``'s own observed events. In
            ``pooled`` or ``partially_pooled`` modes, all observed shared events.
        """
        idx = self._task_index(task)
        if self.config.mode == "separate":
            return frozenset(self._state.payload.tasks[idx].seen_events)
        return frozenset(self._state.payload.shared.seen_events)

    def weights(self, task: Reference) -> PoolingDecision:
        """Compute current simplex weights for ``task`` without mutating state.

        Parameters
        ----------
        task : Reference
            Registered task identifier.

        Returns
        -------
        PoolingDecision
            Exact task weights, effective shrinkage ratio and provenance count.
        """
        idx = self._task_index(task)
        schema = self.config.tasks[idx]
        task_stats = self._state.payload.tasks[idx]
        shared_stats = self._state.payload.shared
        scores, ratio = _effective_scores(self.config.mode, self.config.shrinkage, task_stats, shared_stats)
        prior_values = tuple(w.value for w in schema.prior.weights)
        simplex = _softmax_weights(self.config.members, prior_values, scores, self.config.learning_rate)
        return PoolingDecision(
            schema_version=1,
            task=schema.task,
            mode=self.config.mode,
            shrinkage=self.config.shrinkage,
            preference=schema.preference,
            weights=simplex,
            effective_shrinkage_ratio=ratio,
            contributing_event_count=len(self.contributing_events(schema.task)),
            state_fingerprint=self._state.fingerprint,
        )

    def _validate_observation(self, obs: TaskObservation) -> tuple[int, str, str]:
        """Validate task schema, preference, member alignment and duplicate event boundary."""
        idx = self._task_index(obs.task)
        schema = self.config.tasks[idx]
        if obs.outcome_semantics != schema.outcome_semantics or obs.horizon != schema.horizon:
            raise ValueError("Observation outcome semantics or horizon differs from declared task schema")
        if obs.preference != schema.preference:
            raise ValueError("Observation preference differs from declared task-owned preference")
        obs_dims = tuple((s.spec.dimension.id, s.spec.dimension.version) for s in obs.losses)
        expected_dims = tuple((m.id, m.version) for m in self.config.members)
        if obs_dims != expected_dims:
            raise ValueError("Observation loss dimensions must match configured members in exact order")
        event_key = _event_key(obs.source_event)
        if event_key in self._state.payload.tasks[idx].seen_events:
            raise ValueError(f"Duplicate source_event {event_key!r} for task {obs.task.id}@{obs.task.version}")
        return idx, event_key, _event_key(obs.dependency_group)

    def observe(self, observation: TaskObservation) -> AlgorithmState[PoolingStatePayload]:
        """Atomically apply one validated task observation to task and shared state.

        Parameters
        ----------
        observation : TaskObservation
            Causal loss observation with explicit task, event, group, scale,
            horizon and task-preference bindings.

        Returns
        -------
        AlgorithmState of PoolingStatePayload
            Updated immutable state snapshot.

        Raises
        ------
        ValueError
            If the task is unknown, the ``(task, source_event)`` pair was
            already applied, outcome semantics/horizon/preference mismatch the
            task schema, or loss member order differs from ``config.members``.
        """
        obs = TaskObservation.model_validate(observation)
        idx, event_key, group_key = self._validate_observation(obs)
        prev_payload = self._state.payload
        prev_task = prev_payload.tasks[idx]

        new_task_losses, new_task_counts = _accumulate_stats(
            prev_task.cumulative_losses, prev_task.observation_counts, obs
        )
        new_task = TaskSufficientStats(
            task=prev_task.task,
            cumulative_losses=new_task_losses,
            observation_counts=new_task_counts,
            seen_events=(*prev_task.seen_events, event_key),
        )

        prev_shared = prev_payload.shared
        already_in_shared = event_key in prev_shared.seen_events
        if self.config.deduplicate_shared_events and already_in_shared:
            new_shared_losses, new_shared_counts = prev_shared.cumulative_losses, prev_shared.observation_counts
        else:
            new_shared_losses, new_shared_counts = _accumulate_stats(
                prev_shared.cumulative_losses, prev_shared.observation_counts, obs
            )

        new_shared = SharedSufficientStats(
            cumulative_losses=new_shared_losses,
            observation_counts=new_shared_counts,
            seen_events=prev_shared.seen_events if already_in_shared else (*prev_shared.seen_events, event_key),
            dependency_groups=(
                prev_shared.dependency_groups
                if group_key in prev_shared.dependency_groups
                else (*prev_shared.dependency_groups, group_key)
            ),
        )

        new_tasks = tuple(new_task if i == idx else row for i, row in enumerate(prev_payload.tasks))
        new_payload = PoolingStatePayload(
            schema_version=1,
            config=self.config,
            shared=new_shared,
            tasks=new_tasks,
            total_observations=prev_payload.total_observations + 1,
        )
        candidate = AlgorithmState[PoolingStatePayload](schema_version=1, binding=self.binding, payload=new_payload)
        self._state = candidate
        return candidate

    def export_state(self) -> AlgorithmState[PoolingStatePayload]:
        """Export complete immutable pooling state for atomic persistence.

        Returns
        -------
        AlgorithmState of PoolingStatePayload
            Revalidated state snapshot.
        """
        return AlgorithmState[PoolingStatePayload].model_validate(self._state)

    def restore_state(self, state: AlgorithmState[PoolingStatePayload]) -> None:
        """Restore a compatible pooling state, rejecting mismatches before assignment.

        Parameters
        ----------
        state : AlgorithmState of PoolingStatePayload
            Previously exported state with exact matching binding and config.

        Raises
        ------
        ValueError
            If state binding or configuration bytes differ from this owner.
        """
        checked = AlgorithmState[PoolingStatePayload].model_validate(state)
        if checked.binding != self.binding or checked.payload.config.to_json() != self.config.to_json():
            raise ValueError("Pooling state restore differs from exact owner binding or configuration")
        self._state = checked


def _expected_loss(decision: PoolingDecision, observation: TaskObservation) -> float | None:
    """Compute realized expected loss over observed experts (renormalized on missingness)."""
    observed_pairs = [
        (w.value, s.value)
        for w, s in zip(decision.weights, observation.losses, strict=True)
        if s.status == "observed" and s.value is not None
    ]
    if not observed_pairs:
        return None
    weight_sum = math.fsum(w for w, _ in observed_pairs)
    if weight_sum <= 0.0:
        return None
    return math.fsum(w * loss for w, loss in observed_pairs) / weight_sum


def _replay_losses(
    config: HierarchicalPoolingConfig,
    observations: Sequence[TaskObservation],
) -> tuple[dict[tuple[str, str], list[float]], HierarchicalHedgeOwner]:
    """Run strict chronological predict-then-observe replay and collect per-task losses."""
    owner = HierarchicalHedgeOwner(config, owner=Reference(id="pooling-replay", version="1"))
    ordered = sorted(observations, key=lambda o: (o.observed_at, o.task.id, o.source_event.id))
    per_task_losses: dict[tuple[str, str], list[float]] = {(s.task.id, s.task.version): [] for s in config.tasks}
    for obs in ordered:
        decision = owner.weights(obs.task)
        realized = _expected_loss(decision, obs)
        if realized is not None:
            per_task_losses[(obs.task.id, obs.task.version)].append(realized)
        owner.observe(obs)
    return per_task_losses, owner


def _with_mode(
    base_config: HierarchicalPoolingConfig,
    mode: PoolingMode,
    shrinkage: float,
) -> HierarchicalPoolingConfig:
    """Return a validated copy of ``base_config`` with the requested mode and shrinkage."""
    return HierarchicalPoolingConfig.model_validate(
        {**base_config.model_dump(mode="python"), "mode": mode, "shrinkage": shrinkage}
    )


def select_pooling_strength(
    base_config: HierarchicalPoolingConfig,
    protocol: PoolingEvaluationProtocol,
    observations: Sequence[TaskObservation],
) -> float:
    """Fit hierarchical shrinkage strictly on eligible training tasks and timestamps.

    Parameters
    ----------
    base_config : HierarchicalPoolingConfig
        Base pooling configuration with validated shared scale and horizon.
    protocol : PoolingEvaluationProtocol
        Pre-outcome protocol fixing ``candidate_shrinkages``, ``training_tasks``
        and ``training_cutoff``.
    observations : sequence of TaskObservation
        Available observations; held-out tasks and post-cutoff records are
        strictly excluded from fitting.

    Returns
    -------
    float
        Best candidate shrinkage ``tau`` minimizing chronological training loss
        (ties broken toward smaller shrinkage, favoring conservative ``0.0``).
    """
    train_keys = {(t.id, t.version) for t in protocol.training_tasks}
    eligible = [
        obs
        for obs in observations
        if (obs.task.id, obs.task.version) in train_keys and obs.observed_at <= protocol.training_cutoff
    ]
    if not eligible:
        return 0.0

    best_tau = 0.0
    best_mean = math.inf
    for tau in sorted(protocol.candidate_shrinkages):
        mode: PoolingMode = "separate" if tau <= 0.0 else "partially_pooled"
        cfg = _with_mode(base_config, mode, tau)
        losses_by_task, _ = _replay_losses(cfg, eligible)
        all_losses = [val for vals in losses_by_task.values() for val in vals]
        mean_val = (math.fsum(all_losses) / len(all_losses)) if all_losses else math.inf
        if mean_val < best_mean - 1e-12:
            best_mean = mean_val
            best_tau = tau
    return best_tau


def _task_summary(
    task: Reference,
    role: TaskRole,
    vals: list[float],
    base_mean: float | None,
) -> TaskEvaluationSummary:
    """Compute one task's replay mean loss and harm relative to separate."""
    mean_loss = (math.fsum(vals) / len(vals)) if vals else None
    harm = (mean_loss - base_mean) if (mean_loss is not None and base_mean is not None) else None
    return TaskEvaluationSummary(
        task=task,
        role=role,
        observation_count=len(vals),
        mean_loss=mean_loss,
        harm_vs_separate=harm,
    )


def _summarize_mode(
    mode: PoolingMode,
    shrinkage: float,
    losses_by_task: dict[tuple[str, str], list[float]],
    separate_means: dict[tuple[str, str], float | None],
    protocol: PoolingEvaluationProtocol,
) -> ModeEvaluationSummary:
    """Build aggregate, held-out and per-task harm summary for one evaluated mode."""
    held_keys = {(t.id, t.version) for t in protocol.held_out_tasks}
    all_tasks = (*protocol.training_tasks, *protocol.held_out_tasks)
    per_task: list[TaskEvaluationSummary] = []
    all_vals: list[float] = []
    held_vals: list[float] = []

    for task in all_tasks:
        key = (task.id, task.version)
        vals = losses_by_task.get(key, [])
        role: TaskRole = "held_out" if key in held_keys else "train"
        all_vals.extend(vals)
        if role == "held_out":
            held_vals.extend(vals)
        per_task.append(_task_summary(task, role, vals, separate_means.get(key)))

    harms = [row.harm_vs_separate for row in per_task if row.harm_vs_separate is not None]
    agg_mean = (math.fsum(all_vals) / len(all_vals)) if all_vals else None
    held_mean = (math.fsum(held_vals) / len(held_vals)) if held_vals else None
    worst_harm = max(harms) if harms else None
    harm_exceeded = worst_harm is not None and worst_harm > protocol.max_task_harm + 1e-12
    return ModeEvaluationSummary(
        mode=mode,
        shrinkage=shrinkage,
        aggregate_mean_loss=agg_mean,
        held_out_mean_loss=held_mean,
        worst_task_harm=worst_harm,
        harm_exceeded=harm_exceeded,
        per_task=tuple(per_task),
    )


_MODE_PRIORITY: dict[PoolingMode, int] = {"separate": 0, "partially_pooled": 1, "pooled": 2}


def _select_admissible_mode(
    summaries: tuple[ModeEvaluationSummary, ...],
    ind_events: int,
    min_independent_events: int,
) -> tuple[PoolingMode, str]:
    """Select the best admissible mode or fall back conservatively to separate."""
    if ind_events < min_independent_events:
        return "separate", "insufficient_independent_events_fallback_to_separate"
    admissible = [s for s in summaries if not s.harm_exceeded and s.held_out_mean_loss is not None]
    if not admissible:
        return "separate", "all_pooling_modes_exceeded_task_harm_fallback_to_separate"
    best = min(
        admissible,
        key=lambda s: (
            s.held_out_mean_loss if s.held_out_mean_loss is not None else math.inf,
            _MODE_PRIORITY[s.mode],
        ),
    )
    if best.mode == "separate":
        return "separate", "separate_retained_as_best_admissible_mode"
    return best.mode, f"admitted_{best.mode}_within_task_harm_bound"


def evaluate_pooling_protocol(
    base_config: HierarchicalPoolingConfig,
    protocol: PoolingEvaluationProtocol,
    observations: Sequence[TaskObservation],
) -> PoolingEvaluationReport:
    """Compare separate, pooled and partially pooled modes under pre-outcome harm gates.

    Parameters
    ----------
    base_config : HierarchicalPoolingConfig
        Validated pooling configuration (must declare shared outcome semantics
        and horizon for comparability).
    protocol : PoolingEvaluationProtocol
        Pre-outcome evaluation protocol fixing train/held-out tasks, training
        cutoff, candidate shrinkages, per-task harm cap and evidence floor.
    observations : sequence of TaskObservation
        Complete chronological observation stream across training and held-out
        tasks.

    Returns
    -------
    PoolingEvaluationReport
        Complete comparison report with conservative fallback to ``separate``
        whenever negative transfer exceeds ``max_task_harm`` or independent
        source events fall below ``min_independent_events``.
    """
    checked_protocol = PoolingEvaluationProtocol.model_validate(protocol)
    selected_tau = select_pooling_strength(base_config, checked_protocol, observations)

    sep_losses, sep_owner = _replay_losses(_with_mode(base_config, "separate", 0.0), observations)
    separate_means = {key: (math.fsum(vals) / len(vals)) if vals else None for key, vals in sep_losses.items()}
    sep_summary = _summarize_mode("separate", 0.0, sep_losses, separate_means, checked_protocol)

    pooled_losses, _ = _replay_losses(_with_mode(base_config, "pooled", 0.0), observations)
    pooled_summary = _summarize_mode("pooled", 0.0, pooled_losses, separate_means, checked_protocol)

    partial_mode: PoolingMode = "partially_pooled"
    partial_losses, _ = _replay_losses(_with_mode(base_config, partial_mode, selected_tau), observations)
    partial_summary = _summarize_mode(partial_mode, selected_tau, partial_losses, separate_means, checked_protocol)

    summaries = (sep_summary, pooled_summary, partial_summary)
    ind_events = sep_owner.independent_source_events
    ind_groups = sep_owner.independent_dependency_groups
    selected_mode, reason = _select_admissible_mode(summaries, ind_events, checked_protocol.min_independent_events)

    return PoolingEvaluationReport(
        schema_version=1,
        protocol_fingerprint=checked_protocol.fingerprint,
        selected_shrinkage=selected_tau,
        selected_mode=selected_mode,
        selection_reason=reason,
        independent_source_events=ind_events,
        independent_dependency_groups=ind_groups,
        total_observations=sep_owner.total_observations,
        summaries=summaries,
    )
