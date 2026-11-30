"""Independent mathematical reference oracles for cross-domain benchmarks.

Every function in this module uses pure Python standard-library arithmetic
(``fractions.Fraction``, ``itertools.product``, ``math``) and intentionally
never imports or calls production COLEMAN solvers, learners, transforms or
accounting helpers.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from fractions import Fraction


@dataclass(frozen=True, slots=True)
class FairDrawOracleResult:
    """Exact rational joint-null enumeration for paired fair-IID policies.

    Attributes
    ----------
    total_paths : int
        Exact number of enumerated draw sequences ``symbols**rounds``.
    difference_distribution : dict of int to Fraction
        Exact probability mass of ``D = successes(A) - successes(B)``.
    mean_difference : Fraction
        Exact rational expectation ``E[D]``.
    joint_variance : Fraction
        Exact rational variance ``Var(D)`` under shared draws.
    independent_binomial_variance : Fraction
        Variance ``2 * rounds * p * (1 - p)`` that an invalid independent-binomial
        difference test would assume.
    lead_probabilities : dict of str to Fraction
        Exact probabilities for predeclared lead events ``A>=1..3`` and ``B>=1..3``.
    expected_gross_payout : Fraction
        Expected gross payout per policy over all rounds.
    expected_paid_cost : Fraction
        Expected paid ticket cost per policy over all rounds.
    expected_net_outcome : Fraction
        Expected net outcome (gross minus paid) per policy.
    """

    total_paths: int
    difference_distribution: dict[int, Fraction]
    mean_difference: Fraction
    joint_variance: Fraction
    independent_binomial_variance: Fraction
    lead_probabilities: dict[str, Fraction]
    expected_gross_payout: Fraction
    expected_paid_cost: Fraction
    expected_net_outcome: Fraction


def distinct_ticket_probability(tickets: int, symbols: int) -> Fraction:
    """Return the exact fair-IID hit probability ``k / N`` for ``k`` distinct tickets.

    Parameters
    ----------
    tickets : int
        Number of distinct symbols purchased for one draw.
    symbols : int
        Number of equally likely symbols ``N``.

    Returns
    -------
    Fraction
        Exact rational probability ``tickets / symbols``.

    Raises
    ------
    ValueError
        If ``symbols < 1`` or ``tickets`` lies outside ``0..symbols``.
    """
    if symbols < 1 or not 0 <= tickets <= symbols:
        raise ValueError("Distinct ticket budget must satisfy 0 <= tickets <= symbols and symbols >= 1")
    return Fraction(tickets, symbols)


def enumerate_fair_draw_joint_null(
    *,
    symbols: int = 4,
    rounds: int = 3,
    ticket_price: Fraction = Fraction(1, 4),
    hit_payout: Fraction = Fraction(1),
) -> FairDrawOracleResult:
    """Enumerate all ``symbols**rounds`` fair IID paths for paired policies A and B.

    Policy A always chooses symbol ``0``. Policy B chooses symbol ``1`` on round 0
    and the previous realized draw on subsequent rounds (strictly eligible past).
    Each policy buys one ticket per round with no prize-pool splitting.

    Parameters
    ----------
    symbols : int, optional
        Number of equally likely symbols ``N`` (default 4).
    rounds : int, optional
        Number of independent draws ``T`` (default 3).
    ticket_price : Fraction, optional
        Exact price paid per ticket per round (default ``1/4``).
    hit_payout : Fraction, optional
        Exact gross payout per matching ticket (default ``1``).

    Returns
    -------
    FairDrawOracleResult
        Exact rational joint distribution, moments, lead-event probabilities
        and ticket accounting.
    """
    if symbols < 2 or rounds < 1 or symbols**rounds > 4096:
        raise ValueError("Fair-draw enumeration requires symbols >= 2, rounds >= 1 and symbols**rounds <= 4096")
    total_paths = symbols**rounds
    counts = dict.fromkeys(range(-rounds, rounds + 1), 0)
    for path in itertools.product(range(symbols), repeat=rounds):
        hits_a = sum(1 for draw in path if draw == 0)
        hits_b = 0
        choice_b = 1
        for draw in path:
            if draw == choice_b:
                hits_b += 1
            choice_b = draw
        counts[hits_a - hits_b] += 1
    dist = {delta: Fraction(cnt, total_paths) for delta, cnt in counts.items()}
    mean = sum((delta * prob for delta, prob in dist.items()), Fraction())
    joint_var = sum(((delta - mean) ** 2 * prob for delta, prob in dist.items()), Fraction())
    p = Fraction(1, symbols)
    indep_var = 2 * rounds * p * (1 - p)
    leads: dict[str, Fraction] = {}
    for threshold in (1, 2, 3):
        leads[f"A_lead_ge_{threshold}"] = sum((prob for delta, prob in dist.items() if delta >= threshold), Fraction())
        leads[f"B_lead_ge_{threshold}"] = sum((prob for delta, prob in dist.items() if delta <= -threshold), Fraction())
    expected_gross = rounds * p * hit_payout
    expected_paid = rounds * ticket_price
    return FairDrawOracleResult(
        total_paths=total_paths,
        difference_distribution=dist,
        mean_difference=mean,
        joint_variance=joint_var,
        independent_binomial_variance=indep_var,
        lead_probabilities=leads,
        expected_gross_payout=expected_gross,
        expected_paid_cost=expected_paid,
        expected_net_outcome=expected_gross - expected_paid,
    )


def _convolve_pmf(left: list[Fraction], right: list[Fraction]) -> list[Fraction]:
    """Return exact rational discrete convolution of two PMFs."""
    out = [Fraction(0)] * (len(left) + len(right) - 1)
    for i, p_left in enumerate(left):
        if p_left == 0:
            continue
        for j, p_right in enumerate(right):
            if p_right == 0:
                continue
            out[i + j] += p_left * p_right
    return out


def exact_bandit_comparators(
    first_half_means: tuple[Fraction, ...],
    second_half_means: tuple[Fraction, ...],
    rounds: int,
) -> tuple[Fraction, Fraction]:
    """Compute exact expected best fixed arm and expected hindsight best arm.

    Assumes independent Bernoulli arm outcomes with ``first_half_means`` for
    the first ``rounds // 2`` steps and ``second_half_means`` for the remaining
    ``rounds // 2`` steps.

    Parameters
    ----------
    first_half_means : tuple of Fraction
        Exact per-arm Bernoulli probabilities for the first half of the horizon.
    second_half_means : tuple of Fraction
        Exact per-arm Bernoulli probabilities for the second half of the horizon.
    rounds : int
        Even positive horizon length.

    Returns
    -------
    tuple of (Fraction, Fraction)
        ``(max_expected_fixed_arm, expected_max_realized_fixed_arm)``.
    """
    if rounds <= 0 or rounds % 2 != 0:
        raise ValueError("Bandit comparator horizon must be an even positive integer")
    half = rounds // 2
    arm_pmfs: list[list[Fraction]] = []
    expected_totals: list[Fraction] = []
    for p1, p2 in zip(first_half_means, second_half_means, strict=True):
        expected_totals.append(half * p1 + half * p2)
        pmf = [Fraction(1)]
        for _ in range(half):
            pmf = _convolve_pmf(pmf, [1 - p1, p1])
        for _ in range(half):
            pmf = _convolve_pmf(pmf, [1 - p2, p2])
        arm_pmfs.append(pmf)
    max_expected = max(expected_totals)
    # Exact CDF of max_a X_a: P(max <= k) = prod_a P(X_a <= k)
    cdfs: list[list[Fraction]] = []
    for pmf in arm_pmfs:
        running = Fraction(0)
        cdf = []
        for prob in pmf:
            running += prob
            cdf.append(running)
        cdfs.append(cdf)
    expected_hindsight = Fraction(0)
    prev_cdf = Fraction(0)
    for k in range(rounds + 1):
        joint_cdf = Fraction(1)
        for cdf in cdfs:
            joint_cdf *= cdf[k]
        expected_hindsight += k * (joint_cdf - prev_cdf)
        prev_cdf = joint_cdf
    return max_expected, expected_hindsight


@dataclass(frozen=True, slots=True)
class ExactL1KktSolution:
    """Independent exact rational KKT solution for bounded-simplex L1 proximity.

    Minimizes ``0.5 * sum((w_i - y_i)^2) + lam * sum(|w_i - o_i|)`` subject to
    ``sum(w_i) == 1`` and ``lower_i <= w_i <= upper_i``.

    Attributes
    ----------
    feasible : bool
        True when ``sum(lower) <= 1 <= sum(upper)`` and ``lower_i <= upper_i``.
    weights : tuple of Fraction or None
        Unique exact primal minimizer when feasible; null when infeasible.
    dual_interval : tuple of (Fraction, Fraction) or None
        Exact closed interval of optimal KKT simplex multipliers ``[nu_min, nu_max]``.
        A non-degenerate interval (``nu_min < nu_max``) witnesses nonunique dual roots.
    objective : Fraction or None
        Exact objective value ``0.5 * ||w - y||_2^2 + lam * ||w - o||_1``.
    """

    feasible: bool
    weights: tuple[Fraction, ...] | None
    dual_interval: tuple[Fraction, Fraction] | None
    objective: Fraction | None


def _scalar_l1_minimizer(y: Fraction, o: Fraction, lo: Fraction, hi: Fraction, lam: Fraction, nu: Fraction) -> Fraction:
    """Return the unique scalar minimizer of 0.5*(w-y)^2 + lam*|w-o| - nu*w on [lo, hi]."""
    right = y + nu - lam
    left = y + nu + lam
    if right > o:
        w = right
    elif left < o:
        w = left
    else:
        w = o
    return min(hi, max(lo, w))


def solve_l1_simplex_box_kkt(
    proposal: tuple[Fraction, ...],
    origin: tuple[Fraction, ...],
    lower: tuple[Fraction, ...],
    upper: tuple[Fraction, ...],
    lam: Fraction,
) -> ExactL1KktSolution:
    """Solve the joint bounded-simplex L1 problem exactly via rational KKT breakpoints.

    Parameters
    ----------
    proposal : tuple of Fraction
        Unconstrained target proposal vector ``y``.
    origin : tuple of Fraction
        Penalty origin vector ``o``.
    lower, upper : tuple of Fraction
        Coordinatewise box bounds ``[l_i, u_i]``.
    lam : Fraction
        Nonnegative L1 movement penalty strength ``lambda``.

    Returns
    -------
    ExactL1KktSolution
        Exact feasibility, unique primal minimizer, optimal dual interval and
        exact rational objective value.
    """
    if lam < 0:
        raise ValueError("L1 penalty strength must be nonnegative")
    if any(lo > hi for lo, hi in zip(lower, upper, strict=True)) or sum(lower) > 1 or sum(upper) < 1:
        return ExactL1KktSolution(feasible=False, weights=None, dual_interval=None, objective=None)

    breakpoints_set: set[Fraction] = set()
    for y, o, lo, hi in zip(proposal, origin, lower, upper, strict=True):
        for target in (lo, o, hi):
            breakpoints_set.add(target - y + lam)
            breakpoints_set.add(target - y - lam)
    breakpoints = sorted(breakpoints_set)

    def total_mass(nu: Fraction) -> Fraction:
        """Sum scalar KKT minimizers across all coordinates at dual value ``nu``."""
        return sum(
            (
                _scalar_l1_minimizer(y, o, lo, hi, lam, nu)
                for y, o, lo, hi in zip(proposal, origin, lower, upper, strict=True)
            ),
            Fraction(),
        )

    masses = [total_mass(nu) for nu in breakpoints]
    exact_indices = [idx for idx, mass in enumerate(masses) if mass == 1]
    if exact_indices:
        nu_min = breakpoints[exact_indices[0]]
        nu_max = breakpoints[exact_indices[-1]]
        nu_star = nu_min
    else:
        nu_star = breakpoints[0]
        for idx in range(len(breakpoints) - 1):
            m0, m1 = masses[idx], masses[idx + 1]
            if m0 < 1 < m1:
                nu0, nu1 = breakpoints[idx], breakpoints[idx + 1]
                nu_star = nu0 + (1 - m0) * (nu1 - nu0) / (m1 - m0)
                break
        nu_min = nu_star
        nu_max = nu_star

    weights = tuple(
        _scalar_l1_minimizer(y, o, lo, hi, lam, nu_star)
        for y, o, lo, hi in zip(proposal, origin, lower, upper, strict=True)
    )
    prox = Fraction(1, 2) * sum(((w - y) ** 2 for w, y in zip(weights, proposal, strict=True)), Fraction())
    l1_term = lam * sum((abs(w - o) for w, o in zip(weights, origin, strict=True)), Fraction())
    return ExactL1KktSolution(
        feasible=True,
        weights=weights,
        dual_interval=(nu_min, nu_max),
        objective=prox + l1_term,
    )


def sequential_prox_then_project(
    proposal: tuple[Fraction, ...],
    origin: tuple[Fraction, ...],
    lower: tuple[Fraction, ...],
    upper: tuple[Fraction, ...],
    lam: Fraction,
) -> tuple[Fraction, ...]:
    """Compute the invalid sequential soft-threshold-then-project shortcut.

    Provided solely as an independent negative reference proving that applying
    coordinatewise soft-thresholding followed by box-simplex projection does
    not solve the joint KKT problem.

    Parameters
    ----------
    proposal, origin, lower, upper : tuple of Fraction
        Problem vectors and box bounds.
    lam : Fraction
        Nonnegative L1 penalty strength.

    Returns
    -------
    tuple of Fraction
        Result of coordinatewise soft-thresholding followed by Euclidean
        projection onto ``{w : sum(w) == 1, lower <= w <= upper}``.
    """
    proxed = tuple(
        _scalar_l1_minimizer(y, o, Fraction(-(10**9)), Fraction(10**9), lam, Fraction(0))
        for y, o in zip(proposal, origin, strict=True)
    )
    projected = solve_l1_simplex_box_kkt(proxed, origin, lower, upper, Fraction(0))
    if not projected.feasible or projected.weights is None:
        raise ValueError("Box-simplex set is infeasible")
    return projected.weights


def reference_past_only_volatility_loss(
    past_values: tuple[Fraction, ...],
    current_value: Fraction,
    *,
    clip_limit: Fraction,
    scale_multiplier: Fraction = Fraction(1),
) -> tuple[Fraction, Fraction, str]:
    """Compute exact past-only sample standard deviation and clipped signed loss.

    Parameters
    ----------
    past_values : tuple of Fraction
        Strictly eligible historical values prior to the decision cutoff.
    current_value : Fraction
        Realized signed outcome to transform into ``[0, 1]`` loss.
    clip_limit : Fraction
        Positive symmetric clipping bound ``c`` on the standardized outcome.
    scale_multiplier : Fraction, optional
        Positive scale multiplier ``k`` (default 1).

    Returns
    -------
    tuple of (Fraction, Fraction, str)
        ``(sample_variance, clipped_loss, clipping_state)`` where
        ``clipping_state`` is ``'none'``, ``'lower'`` or ``'upper'``.
    """
    n = len(past_values)
    if n < 2:
        raise ValueError("At least two eligible past observations are required for sample variance")
    if clip_limit <= 0 or scale_multiplier <= 0:
        raise ValueError("Clip limit and scale multiplier must be positive")
    mean = sum(past_values, Fraction()) / n
    sample_var = sum(((x - mean) ** 2 for x in past_values), Fraction()) / (n - 1)
    if sample_var == 0:
        raise ValueError("Zero sample variance cannot normalize outcomes")
    sd = math.sqrt(float(sample_var))
    denom = float(scale_multiplier) * sd
    z = float(current_value) / denom
    bound = float(clip_limit)
    raw_loss = (bound - z) / (2.0 * bound)
    if raw_loss < 0.0:
        clipped_loss = 0.0
        clip_state = "lower"
    elif raw_loss > 1.0:
        clipped_loss = 1.0
        clip_state = "upper"
    else:
        clipped_loss = raw_loss
        clip_state = "none"
    loss = Fraction.from_float(clipped_loss)
    return sample_var, loss, clip_state


def _normal_equations(
    features: tuple[tuple[float, ...], ...],
    targets: tuple[float, ...],
    regularization: float,
) -> list[list[float]]:
    """Build the augmented normal-equations matrix ``[X^T X + lambda*I | X^T y]``."""
    dim = len(features[0])
    matrix = [[regularization if i == j else 0.0 for j in range(dim)] for i in range(dim)]
    rhs = [0.0] * dim
    for row, y in zip(features, targets, strict=True):
        for i in range(dim):
            rhs[i] += row[i] * y
            for j in range(dim):
                matrix[i][j] += row[i] * row[j]
    return [matrix[i] + [rhs[i]] for i in range(dim)]


def _eliminate_column(aug: list[list[float]], col: int, dim: int) -> None:
    """Eliminate one pivot column in-place using partial pivoting."""
    pivot_row = max(range(col, dim), key=lambda r, col_idx=col: abs(aug[r][col_idx]))
    aug[col], aug[pivot_row] = aug[pivot_row], aug[col]
    pivot = aug[col][col]
    if math.isclose(pivot, 0.0, abs_tol=1e-15):
        raise ValueError("Singular normal equations matrix")
    for j in range(col, dim + 1):
        aug[col][j] /= pivot
    for row_idx in range(dim):
        if row_idx == col:
            continue
        factor = aug[row_idx][col]
        for j in range(col, dim + 1):
            aug[row_idx][j] -= factor * aug[col][j]


def reference_batch_ridge(
    features: tuple[tuple[float, ...], ...],
    targets: tuple[float, ...],
    regularization: float,
) -> tuple[float, ...]:
    """Solve ``(X^T X + lambda * I) beta = X^T y`` independently via Gaussian elimination.

    Parameters
    ----------
    features : tuple of tuple of float
        Eligible prefix design rows.
    targets : tuple of float
        Eligible prefix scalar targets.
    regularization : float
        Positive ridge regularization strength ``lambda``.

    Returns
    -------
    tuple of float
        Closed-form batch ridge coefficient vector ``beta``.
    """
    if regularization <= 0 or not features:
        raise ValueError("Batch ridge requires positive regularization and nonempty features")
    dim = len(features[0])
    aug = _normal_equations(features, targets, regularization)
    for col in range(dim):
        _eliminate_column(aug, col, dim)
    return tuple(aug[i][dim] for i in range(dim))


def reference_funded_book_step(
    cash: Fraction,
    units: tuple[Fraction, ...],
    prices: tuple[Fraction, ...],
    target_weights: tuple[Fraction, ...],
    fee_rate: Fraction,
    recurring_fee: Fraction = Fraction(0),
) -> tuple[Fraction, tuple[Fraction, ...], Fraction, Fraction]:
    """Reconcile one exact self-financing portfolio rebalance independently.

    Parameters
    ----------
    cash : Fraction
        Pre-rebalance cash balance.
    units : tuple of Fraction
        Pre-rebalance asset unit holdings.
    prices : tuple of Fraction
        Current strictly positive asset prices.
    target_weights : tuple of Fraction
        Nonnegative target weights summing to at most 1.
    fee_rate : Fraction
        Proportional turnover fee rate (never an L1 objective penalty).
    recurring_fee : Fraction, optional
        Fixed recurring fee per rebalance (default 0).

    Returns
    -------
    tuple of (Fraction, tuple of Fraction, Fraction, Fraction)
        ``(post_cash, post_units, total_fee_paid, post_net_value)``.
    """
    amounts = tuple(u * p for u, p in zip(units, prices, strict=True))
    gross = cash + sum(amounts, Fraction())
    available = gross - recurring_fee
    if available < 0:
        raise ValueError("Gross book value cannot fund recurring fee")
    knots = {Fraction(0), available}
    for amt, w in zip(amounts, target_weights, strict=True):
        if w > 0 and 0 < amt / w < available:
            knots.add(amt / w)
    ordered = sorted(knots)
    post_value: Fraction | None = None
    for lo, hi in zip(ordered, ordered[1:], strict=False):
        mid = (lo + hi) / 2
        signs = [1 if w * mid >= amt else -1 for amt, w in zip(amounts, target_weights, strict=True)]
        intercept = fee_rate * sum((s * amt for s, amt in zip(signs, amounts, strict=True)), Fraction())
        slope = 1 + fee_rate * sum((s * w for s, w in zip(signs, target_weights, strict=True)), Fraction())
        cand = (available + intercept) / slope
        if lo <= cand <= hi:
            post_value = cand
            break
    if post_value is None:
        post_value = available
    post_amounts = tuple(w * post_value for w in target_weights)
    turnover = sum((abs(pa - amt) for pa, amt in zip(post_amounts, amounts, strict=True)), Fraction())
    total_fee = recurring_fee + fee_rate * turnover
    post_units = tuple(pa / p for pa, p in zip(post_amounts, prices, strict=True))
    post_cash = gross - total_fee - sum(post_amounts, Fraction())
    return post_cash, post_units, total_fee, post_value
