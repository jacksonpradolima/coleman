"""Ordinal pairwise preference learning and Wierzbicki reference-point search (#367).

Keeps human preference state strictly separate from outcome feedback, enforces
causal availability cutoffs and lineage boundaries, bounds query and solver
work, and reports held-out judgment prediction, respondent burden, feasibility,
and domain objective separately.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

from coleman.core.identity import Reference, ordered_references
from coleman.core.primitives import canonical_json, fingerprint
from coleman.core.temporal import Timestamp
from coleman.learning.preference_support_contracts import (
    DisplayedAlternative,
    EvidenceDisposition,
    HumanJudgment,
    PreferenceEvaluationReport,
    PreferenceInferenceConfig,
    PreferenceMethodComparison,
    PreferenceStatePayload,
    ReferencePointDecision,
    ReferencePointSpec,
    RespondentBurden,
)
from coleman.objectives.bindings import DefinitionBinding
from coleman.state.contracts import AlgorithmState, StateBinding

PREFERENCE_CODEC = Reference(id="ordinal-pairwise-preference-state", version="1")
PREFERENCE_IMPLEMENTATION = DefinitionBinding(
    reference=Reference(id="ordinal-bradley-terry-l2-newton", version="1"),
    definition_fingerprint=fingerprint(
        {
            "family": "ordinal-pairwise-bradley-terry-l2",
            "loss": "sum_log1p_exp(-y * theta^T (x_L - x_R)) + 0.5 * lambda * ||theta||_2^2",
            "scale": "ordinal_dimensionless_not_monetary_utility",
            "tie_abstain": "recorded_in_burden_excluded_from_binary_votes",
            "solver": "damped_newton_cholesky_bounded_iterations",
        }
    ),
)


def _judgment_key(ref: Reference) -> str:
    """Return unambiguous collision-free canonical key for a versioned Reference."""
    return canonical_json([ref.id, ref.version])


def _sigmoid(z: float) -> float:
    """Compute numerically stable logistic sigmoid in binary64."""
    if z >= 0.0:
        return 1.0 / (1.0 + math.exp(-z))
    exp_z = math.exp(z)
    return exp_z / (1.0 + exp_z)


def _solve_spd(matrix: list[list[float]], rhs: list[float]) -> list[float]:
    """Solve symmetric positive-definite linear system via Cholesky factorization."""
    dim = len(rhs)
    lower = [[0.0] * dim for _ in range(dim)]
    for i in range(dim):
        for j in range(i + 1):
            total = math.fsum(lower[i][k] * lower[j][k] for k in range(j))
            if i == j:
                diag = matrix[i][i] - total
                if not math.isfinite(diag) or diag <= 1e-15:
                    raise ValueError("Preference Hessian is not strictly positive definite")
                lower[i][j] = math.sqrt(diag)
            else:
                lower[i][j] = (matrix[i][j] - total) / lower[j][j]
    y = [0.0] * dim
    for i in range(dim):
        y[i] = (rhs[i] - math.fsum(lower[i][k] * y[k] for k in range(i))) / lower[i][i]
    x = [0.0] * dim
    for i in range(dim - 1, -1, -1):
        x[i] = (y[i] - math.fsum(lower[k][i] * x[k] for k in range(i + 1, dim))) / lower[i][i]
    return x


def _extract_decisive_pairs(
    judgments: Sequence[HumanJudgment],
) -> list[tuple[tuple[float, ...], float]]:
    """Return ``(x_left - x_right, y)`` pairs for decisive pairwise votes only."""
    pairs: list[tuple[tuple[float, ...], float]] = []
    for item in judgments:
        if item.outcome == "prefer_left":
            sign = 1.0
        elif item.outcome == "prefer_right":
            sign = -1.0
        else:
            continue
        diff = tuple(
            float(lv.value) - float(rv.value)
            for lv, rv in zip(item.left.attributes, item.right.attributes, strict=True)
            if lv.value is not None and rv.value is not None
        )
        pairs.append((diff, sign))
    return pairs


def _bt_objective(
    theta: Sequence[float],
    pairs: Sequence[tuple[tuple[float, ...], float]],
    regularization: float,
) -> float:
    """Evaluate strictly convex L2-regularized Bradley-Terry objective."""
    loss = 0.5 * regularization * math.fsum(t * t for t in theta)
    for diff, sign in pairs:
        margin = sign * math.fsum(t * d for t, d in zip(theta, diff, strict=True))
        if margin >= 0.0:
            loss += math.log1p(math.exp(-margin))
        else:
            loss += -margin + math.log1p(math.exp(margin))
    return loss


def _damped_step(
    theta: list[float],
    step: list[float],
    grad: list[float],
    pairs: Sequence[tuple[tuple[float, ...], float]],
    regularization: float,
) -> list[float]:
    """Backtracking Armijo line search along the Newton descent direction."""
    base_obj = _bt_objective(theta, pairs, regularization)
    directional = math.fsum(g * s for g, s in zip(grad, step, strict=True))
    alpha = 1.0
    for _ in range(25):
        candidate = [t - alpha * s for t, s in zip(theta, step, strict=True)]
        if all(math.isfinite(val) for val in candidate) and (
            _bt_objective(candidate, pairs, regularization) <= base_obj - 1e-4 * alpha * directional + 1e-15
        ):
            return candidate
        alpha *= 0.5
    raise ValueError("Preference damped Newton line search failed to find a descent step")


def _gradient_and_hessian(
    theta: Sequence[float],
    pairs: Sequence[tuple[tuple[float, ...], float]],
    regularization: float,
) -> tuple[list[float], list[list[float]]]:
    """Compute exact L2-regularized Bradley-Terry gradient and SPD Hessian."""
    dim = len(theta)
    grad = [regularization * theta[i] for i in range(dim)]
    hess = [[regularization if i == j else 0.0 for j in range(dim)] for i in range(dim)]
    for diff, sign in pairs:
        margin = math.fsum(theta[i] * diff[i] for i in range(dim))
        prob_wrong = _sigmoid(-sign * margin)
        weight = prob_wrong * (1.0 - prob_wrong)
        for i in range(dim):
            grad[i] -= sign * prob_wrong * diff[i]
            for j in range(dim):
                hess[i][j] += weight * diff[i] * diff[j]
    return grad, hess


def _fit_bradley_terry_l2(
    dim: int,
    pairs: Sequence[tuple[tuple[float, ...], float]],
    regularization: float,
    max_iterations: int,
    tolerance: float,
) -> tuple[float, ...]:
    """Fit L2-regularized Bradley-Terry ordinal weights via damped Newton-Raphson."""
    if not pairs:
        return (0.0,) * dim
    theta = [0.0] * dim
    for _ in range(max_iterations):
        grad, hess = _gradient_and_hessian(theta, pairs, regularization)
        if max(abs(g) for g in grad) <= tolerance:
            return tuple(theta)
        step = _solve_spd(hess, grad)
        theta = _damped_step(theta, step, grad, pairs, regularization)
    final_grad, _ = _gradient_and_hessian(theta, pairs, regularization)
    if max(abs(g) for g in final_grad) <= tolerance:
        return tuple(theta)
    raise ValueError("Preference damped Newton solver did not converge within max_iterations")


def _canonical_pair_vote(item: HumanJudgment) -> tuple[tuple[tuple[str, str], tuple[str, str]], int]:
    """Return collision-free canonical unordered pair key and oriented decisive vote (+1 / -1)."""
    left_key = (item.left.alternative.id, item.left.alternative.version)
    right_key = (item.right.alternative.id, item.right.alternative.version)
    direction = 1 if item.outcome == "prefer_left" else -1
    if left_key < right_key:
        return (left_key, right_key), direction
    return (right_key, left_key), -direction


def compute_respondent_burden(
    judgments: Sequence[HumanJudgment],
    query_budget: int,
) -> RespondentBurden:
    """Count query usage, ties, abstentions and contradictory decisive pairs.

    Parameters
    ----------
    judgments : sequence of HumanJudgment
        Admitted human judgments.
    query_budget : int
        Declared maximum query budget.

    Returns
    -------
    RespondentBurden
        Exact burden and pairwise consistency diagnostics.
    """
    decisive = 0
    ties = 0
    abstains = 0
    pair_votes: dict[tuple[tuple[str, str], tuple[str, str]], set[int]] = {}
    for item in judgments:
        if item.outcome == "tie":
            ties += 1
        elif item.outcome == "abstain":
            abstains += 1
        else:
            decisive += 1
            canon, vote = _canonical_pair_vote(item)
            pair_votes.setdefault(canon, set()).add(vote)
    inconsistent = sum(1 for votes in pair_votes.values() if len(votes) > 1)
    return RespondentBurden(
        queries_used=len(judgments),
        query_budget=query_budget,
        decisive_count=decisive,
        tie_count=ties,
        abstain_count=abstains,
        inconsistent_pair_count=inconsistent,
    )


class PreferenceLearnerOwner:
    """Own ordinal pairwise preference state separately from outcome feedback.

    Parameters
    ----------
    config : PreferenceInferenceConfig
        Immutable attribute schema, L2 regularization and query/solver bounds.
    owner : Reference
        Stable caller-owned component identity included in exported state.

    Notes
    -----
    Fitted coefficients define a dimensionless ordinal ranking score, not a
    cardinal monetary expected utility. Late judgments (``available_at`` after
    an earlier decision cutoff) must be filtered by ``evaluate_preference_protocol``
    (or caller causal-cutoff filtering) and never retroactively alter past decisions.
    """

    def __init__(self, config: PreferenceInferenceConfig, *, owner: Reference) -> None:
        """Initialize zeroed ordinal weights and empty judgment history.

        Parameters
        ----------
        config : PreferenceInferenceConfig
            Validated preference inference configuration.
        owner : Reference
            Stable logical owner identity.
        """
        checked = PreferenceInferenceConfig.model_validate(config)
        binding = StateBinding(
            owner=Reference.model_validate(owner),
            implementation=PREFERENCE_IMPLEMENTATION,
            state_codec=PREFERENCE_CODEC,
            configuration_fingerprint=checked.fingerprint,
        )
        payload = PreferenceStatePayload(
            schema_version=1,
            config=checked,
            coefficients=(0.0,) * len(checked.attributes),
            judgments=(),
            seen_judgment_keys=(),
        )
        self._state = AlgorithmState[PreferenceStatePayload](schema_version=1, binding=binding, payload=payload)

    @property
    def config(self) -> PreferenceInferenceConfig:
        """Return the immutable preference configuration.

        Returns
        -------
        PreferenceInferenceConfig
            Active inference configuration.
        """
        return self._state.payload.config

    @property
    def binding(self) -> StateBinding:
        """Return exact state binding for checkpoint verification.

        Returns
        -------
        StateBinding
            Owner, implementation, codec and configuration fingerprint.
        """
        return self._state.binding

    @property
    def coefficients(self) -> tuple[float, ...]:
        """Return fitted dimensionless ordinal weights.

        Returns
        -------
        tuple of float
            Ordinal weights in configured attribute order.
        """
        return self._state.payload.coefficients

    @property
    def burden(self) -> RespondentBurden:
        """Return current respondent query burden and consistency diagnostics.

        Returns
        -------
        RespondentBurden
            Burden metrics across admitted judgments.
        """
        return compute_respondent_burden(self._state.payload.judgments, self.config.query_budget)

    def _check_attributes(self, alt: DisplayedAlternative) -> None:
        """Verify alternative attributes match configured specs and units."""
        expected = tuple(item.spec for item in self.config.attributes)
        actual = tuple(s.spec for s in alt.attributes)
        if actual != expected:
            raise ValueError("Alternative attributes differ from configured preference attribute schemas/units")

    def admit(self, judgment: HumanJudgment) -> AlgorithmState[PreferenceStatePayload]:
        """Atomically admit one human judgment within query budget and refit weights.

        Parameters
        ----------
        judgment : HumanJudgment
            Versioned pairwise judgment with matching attribute schemas/units.

        Returns
        -------
        AlgorithmState of PreferenceStatePayload
            Updated immutable preference state.

        Raises
        ------
        ValueError
            If query budget is exhausted, ``judgment`` is duplicate, scale is
            not ``ordinal_pairwise``, or attribute schemas/units disagree.
        """
        checked = HumanJudgment.model_validate(judgment)
        if checked.scale != "ordinal_pairwise":
            raise ValueError("PreferenceLearnerOwner accepts only scale='ordinal_pairwise' judgments")
        self._check_attributes(checked.left)
        self._check_attributes(checked.right)
        key = _judgment_key(checked.judgment)
        prev = self._state.payload
        if key in prev.seen_judgment_keys:
            raise ValueError(f"Duplicate HumanJudgment key: {key!r}")
        if len(prev.judgments) >= self.config.query_budget:
            raise ValueError("Human judgment exceeds configured query_budget")

        updated_judgments = (*prev.judgments, checked)
        pairs = _extract_decisive_pairs(updated_judgments)
        new_coeffs = _fit_bradley_terry_l2(
            len(self.config.attributes),
            pairs,
            self.config.regularization,
            self.config.max_iterations,
            self.config.tolerance,
        )
        new_payload = PreferenceStatePayload(
            schema_version=1,
            config=self.config,
            coefficients=new_coeffs,
            judgments=updated_judgments,
            seen_judgment_keys=(*prev.seen_judgment_keys, key),
        )
        candidate = AlgorithmState[PreferenceStatePayload](
            schema_version=1,
            binding=self.binding,
            payload=new_payload,
        )
        self._state = candidate
        return candidate

    def score(self, alternative: DisplayedAlternative) -> float:
        """Compute dimensionless ordinal score ``theta^T x`` without mutating state.

        Parameters
        ----------
        alternative : DisplayedAlternative
            Alternative with exact matching attribute schemas and units.

        Returns
        -------
        float
            Dimensionless ordinal preference score (higher is preferred).
        """
        checked = DisplayedAlternative.model_validate(alternative)
        self._check_attributes(checked)
        return math.fsum(
            c * float(s.value)
            for c, s in zip(self.coefficients, checked.attributes, strict=True)
            if s.value is not None
        )

    def predict_pairwise(self, left: DisplayedAlternative, right: DisplayedAlternative) -> float:
        """Return Bradley-Terry probability ``P(left preferred to right)`` in ``(0, 1)``.

        Parameters
        ----------
        left, right : DisplayedAlternative
            Pair of alternatives with matching attribute schemas and units.

        Returns
        -------
        float
            Estimated pairwise preference probability under fitted ordinal model.
        """
        return _sigmoid(self.score(left) - self.score(right))

    def export_state(self) -> AlgorithmState[PreferenceStatePayload]:
        """Export complete immutable preference state for persistence.

        Returns
        -------
        AlgorithmState of PreferenceStatePayload
            Revalidated state snapshot.
        """
        return AlgorithmState[PreferenceStatePayload].model_validate(self._state)

    def restore_state(self, state: AlgorithmState[PreferenceStatePayload]) -> None:
        """Restore a compatible preference state, rejecting mismatches before assignment.

        Parameters
        ----------
        state : AlgorithmState of PreferenceStatePayload
            Previously exported state with exact matching binding and config.

        Raises
        ------
        ValueError
            If state binding or configuration differs from this owner.
        """
        checked = AlgorithmState[PreferenceStatePayload].model_validate(state)
        if checked.binding != self.binding or checked.payload.config.to_json() != self.config.to_json():
            raise ValueError("Preference state restore differs from exact owner binding or configuration")
        self._state = checked


def _directed_gaps(spec: ReferencePointSpec, alt: DisplayedAlternative) -> tuple[float, ...]:
    """Compute signed gaps ``d_j(x_j, z*_j)`` where ``<= 0`` meets or beats aspiration."""
    expected = tuple(item.spec for item in spec.attributes)
    actual = tuple(s.spec for s in alt.attributes)
    if actual != expected:
        raise ValueError("Alternative attributes differ from ReferencePointSpec attribute schemas/units")
    gaps: list[float] = []
    for attr, asp, obs in zip(spec.attributes, spec.aspirations, alt.attributes, strict=True):
        val = float(obs.value) if obs.value is not None else 0.0
        target = float(asp.value) if asp.value is not None else 0.0
        gap = (val - target) if attr.direction == "minimize" else (target - val)
        gaps.append(gap)
    return tuple(gaps)


def select_reference_point_alternative(
    spec: ReferencePointSpec,
    alternatives: Sequence[DisplayedAlternative],
    *,
    feasible_flags: Sequence[bool] | None = None,
) -> ReferencePointDecision:
    """Select an alternative minimizing Wierzbicki's achievement scalarizing function.

    Parameters
    ----------
    spec : ReferencePointSpec
        Declared aspirations, optimization directions, positive weights and
        augmentation parameter ``rho > 0``.
    alternatives : sequence of DisplayedAlternative
        Candidate multiobjective alternatives.
    feasible_flags : sequence of bool or None, optional
        Explicit feasibility mask aligned with ``alternatives``; defaults to
        all True when omitted.

    Returns
    -------
    ReferencePointDecision
        Selected feasible alternative, exact achievement score, and explicit
        flag distinguishing achievable vs impossible aspirations.
    """
    checked = ReferencePointSpec.model_validate(spec)
    flags = (True,) * len(alternatives) if feasible_flags is None else tuple(feasible_flags)
    if len(flags) != len(alternatives):
        raise ValueError("feasible_flags length must match alternatives length")

    feasible_alts = [alt for alt, ok in zip(alternatives, flags, strict=True) if ok]
    if not feasible_alts:
        return ReferencePointDecision(
            schema_version=1,
            selected=None,
            achievement_score=None,
            aspiration_feasible=False,
            feasible_count=0,
            status="infeasible",
        )

    best_alt: DisplayedAlternative | None = None
    best_score = math.inf
    any_aspiration_met = False
    for alt in feasible_alts:
        gaps = _directed_gaps(checked, alt)
        if all(g <= 0.0 for g in gaps):
            any_aspiration_met = True
        weighted = [w * g for w, g in zip(checked.weights, gaps, strict=True)]
        score = max(weighted) + checked.augmentation * math.fsum(weighted)
        if score < best_score:
            best_score = score
            best_alt = alt

    status = "selected" if any_aspiration_met else "impossible_aspiration_projected"
    return ReferencePointDecision(
        schema_version=1,
        selected=best_alt.alternative if best_alt is not None else None,
        achievement_score=best_score,
        aspiration_feasible=any_aspiration_met,
        feasible_count=len(feasible_alts),
        status=status,
    )


def _held_out_accuracy(
    scorer: Callable[[DisplayedAlternative], float | None],
    held_out: Sequence[HumanJudgment],
) -> float | None:
    """Compute order-symmetric held-out accuracy on actual displayed alternatives."""
    decisive = [j for j in held_out if j.outcome in {"prefer_left", "prefer_right"}]
    if not decisive:
        return None
    correct = 0.0
    evaluated = 0
    for item in decisive:
        l_score = scorer(item.left)
        r_score = scorer(item.right)
        if l_score is None or r_score is None:
            continue
        evaluated += 1
        if math.isclose(l_score, r_score, rel_tol=0.0, abs_tol=1e-12):
            correct += 0.5
        elif (l_score > r_score and item.outcome == "prefer_left") or (
            r_score > l_score and item.outcome == "prefer_right"
        ):
            correct += 1.0
    return (correct / evaluated) if evaluated > 0 else None


def _compare_scored_method(
    method: str,
    scorer: Callable[[DisplayedAlternative], float | None],
    feasible_items: Sequence[tuple[int, DisplayedAlternative, float]],
    held_out: Sequence[HumanJudgment],
) -> PreferenceMethodComparison:
    """Build one PreferenceMethodComparison using the actual alternative scorer."""
    scored_feasible = [(row, scorer(row[1])) for row in feasible_items]
    valid = [(row, val) for row, val in scored_feasible if val is not None]
    choice = max(valid, key=lambda pair: pair[1])[0] if valid else None
    return PreferenceMethodComparison(
        method=method,  # type: ignore[arg-type]
        selected_alternative=choice[1].alternative if choice else None,
        held_out_judgment_accuracy=_held_out_accuracy(scorer, held_out),
        domain_objective_value=choice[2] if choice else None,
        feasible=choice is not None,
    )


def _reference_point_score(spec: ReferencePointSpec, alt: DisplayedAlternative) -> float:
    """Return negated Wierzbicki achievement score for one alternative (higher is better)."""
    gaps = _directed_gaps(spec, alt)
    weighted = [w * g for w, g in zip(spec.weights, gaps, strict=True)]
    return -(max(weighted) + spec.augmentation * math.fsum(weighted))


def _check_finite_sequence(values: Sequence[float], label: str) -> None:
    """Reject booleans and nonfinite values in numeric protocol inputs."""
    for val in values:
        if type(val) is bool or not math.isfinite(val):  # pylint: disable=unidiomatic-typecheck
            raise ValueError(f"{label} must contain only finite non-boolean floats")


def _direct_score(
    config: PreferenceInferenceConfig,
    direct_weights: Sequence[float],
    alt: DisplayedAlternative,
) -> float:
    """Score one displayed alternative using direct linear weights with schema check."""
    expected = tuple(item.spec for item in config.attributes)
    if tuple(s.spec for s in alt.attributes) != expected:
        raise ValueError("Alternative attributes differ from configured attribute schemas/units")
    return math.fsum(
        w * float(s.value) for w, s in zip(direct_weights, alt.attributes, strict=True) if s.value is not None
    )


def evaluate_preference_protocol(
    config: PreferenceInferenceConfig,
    reference_point: ReferencePointSpec,
    alternatives: Sequence[DisplayedAlternative],
    *,
    judgments: Sequence[HumanJudgment],
    cutoff: Timestamp,
    lineage: Reference,
    direct_weights: Sequence[float],
    domain_objectives: Sequence[float],
    feasible_flags: Sequence[bool] | None = None,
    evidence_disposition: EvidenceDisposition = "synthetic_mechanics_only",
) -> PreferenceEvaluationReport:
    """Compare no-preference, direct-utility, inferred-pairwise and reference-point modes.

    Parameters
    ----------
    config : PreferenceInferenceConfig
        Ordinal pairwise inference configuration and query budget.
    reference_point : ReferencePointSpec
        Multiobjective aspiration point and weights.
    alternatives : sequence of DisplayedAlternative
        Candidate multiobjective alternatives (unique references required).
    judgments : sequence of HumanJudgment
        All available human judgments; only judgments matching ``lineage`` with
        ``available_at <= cutoff`` enter training. Later judgments are evaluated
        as held-out judgments without leaking into training.
    cutoff : Timestamp
        Strict causal cutoff separating training vs late/held-out judgments.
    lineage : Reference
        Active preference lineage; judgments from other lineages are excluded
        from training.
    direct_weights : sequence of float
        Explicit finite direct-utility linear weights for the direct-specification
        baseline.
    domain_objectives : sequence of float
        Separate finite domain objective values (higher is better) aligned with
        ``alternatives``.
    feasible_flags : sequence of bool or None, optional
        Feasibility mask aligned with ``alternatives``.
    evidence_disposition : {'synthetic_mechanics_only', 'prospective_human_admitted'}, optional
        Honest evidence boundary (defaults to ``'synthetic_mechanics_only'``).

    Returns
    -------
    PreferenceEvaluationReport
        Separate held-out judgment prediction, respondent burden, feasibility
        and domain objective comparisons.
    """
    if len(direct_weights) != len(config.attributes):
        raise ValueError("direct_weights length must match configured attributes")
    if len(domain_objectives) != len(alternatives):
        raise ValueError("domain_objectives length must match alternatives")
    _check_finite_sequence(direct_weights, "direct_weights")
    _check_finite_sequence(domain_objectives, "domain_objectives")
    ordered_references(tuple(a.alternative for a in alternatives))
    flags = (True,) * len(alternatives) if feasible_flags is None else tuple(feasible_flags)
    if len(flags) != len(alternatives):
        raise ValueError("feasible_flags length must match alternatives length")

    train_judgments = [j for j in judgments if j.lineage == lineage and j.available_at <= cutoff]
    held_out = [j for j in judgments if j.lineage == lineage and j.available_at > cutoff]

    owner = PreferenceLearnerOwner(config, owner=Reference(id="pref-eval", version="1"))
    for item in train_judgments[: config.query_budget]:
        owner.admit(item)

    alt_map = {(a.alternative.id, a.alternative.version): domain_objectives[i] for i, a in enumerate(alternatives)}
    feasible_items = [(i, a, domain_objectives[i]) for i, a in enumerate(alternatives) if flags[i]]

    def _no_pref_scorer(alt: DisplayedAlternative) -> float | None:
        """Return candidate domain objective or None for unseen alternatives."""
        return alt_map.get((alt.alternative.id, alt.alternative.version))

    def _direct_scorer(alt: DisplayedAlternative) -> float:
        """Return direct linear utility score for one displayed alternative."""
        return _direct_score(config, direct_weights, alt)

    def _rp_scorer(alt: DisplayedAlternative) -> float:
        """Return negated Wierzbicki achievement score for one displayed alternative."""
        return _reference_point_score(reference_point, alt)

    rp_decision = select_reference_point_alternative(reference_point, alternatives, feasible_flags=flags)
    rp_obj = alt_map[(rp_decision.selected.id, rp_decision.selected.version)] if rp_decision.selected else None

    comparisons = (
        _compare_scored_method("no_preference", _no_pref_scorer, feasible_items, held_out),
        _compare_scored_method("direct_utility", _direct_scorer, feasible_items, held_out),
        _compare_scored_method("inferred_pairwise", owner.score, feasible_items, held_out),
        PreferenceMethodComparison(
            method="reference_point",
            selected_alternative=rp_decision.selected,
            held_out_judgment_accuracy=_held_out_accuracy(_rp_scorer, held_out),
            domain_objective_value=rp_obj,
            feasible=rp_decision.selected is not None,
        ),
    )

    return PreferenceEvaluationReport(
        schema_version=1,
        evidence_disposition=evidence_disposition,
        cutoff=cutoff,
        burden=owner.burden,
        aspiration_feasible=rp_decision.aspiration_feasible,
        comparisons=comparisons,
    )
