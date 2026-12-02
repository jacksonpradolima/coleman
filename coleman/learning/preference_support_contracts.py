"""Versioned contracts for preference learning and multiobjective decision support (#367).

Separates human preference judgments from outcome feedback, distinguishes ordinal
pairwise scores from cardinal monetary utility, bounds respondent query burden,
and keeps explicit no-preference and direct-utility modes operational.
"""

from __future__ import annotations

from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from coleman.core.base import CoreContract, CoreImmutable
from coleman.core.identity import Reference, ordered_references
from coleman.core.numeric import Binary64, Scalar, ScalarSpec
from coleman.core.primitives import Fingerprint, canonical_json
from coleman.core.temporal import Timestamp
from coleman.objectives.bindings import DefinitionLineage

PreferenceScale = Literal["ordinal_pairwise", "reference_point_aspiration"]
JudgmentOutcome = Literal["prefer_left", "prefer_right", "tie", "abstain"]
ObjectiveDirection = Literal["minimize", "maximize"]
PreferenceMethod = Literal["no_preference", "direct_utility", "inferred_pairwise", "reference_point"]
EvidenceDisposition = Literal["synthetic_mechanics_only", "prospective_human_admitted"]

MAX_ATTRIBUTES = 16
MAX_JUDGMENTS = 4096
MAX_ALTERNATIVES = 512
Count = Annotated[int, Field(strict=True, ge=0, le=MAX_JUDGMENTS)]


class ObjectiveAttributeSpec(CoreImmutable):
    """Declare one multiobjective attribute with exact units and optimization direction.

    Attributes
    ----------
    spec : ScalarSpec
        Dimension identity, exact units/meaning, role and optional bounds.
    direction : {'minimize', 'maximize'}
        Optimization direction for this attribute.
    """

    spec: ScalarSpec
    direction: ObjectiveDirection


class DisplayedAlternative(CoreImmutable):
    """Immutable alternative and exact attributes displayed to a human respondent.

    Attributes
    ----------
    alternative : Reference
        Stable versioned alternative identifier.
    attributes : tuple of Scalar
        Ordered observed finite attribute scalars displayed for this option.
    """

    alternative: Reference
    attributes: Annotated[tuple[Scalar, ...], Field(min_length=1, max_length=MAX_ATTRIBUTES)]

    @model_validator(mode="after")
    def _validate_observed(self) -> Self:
        """Require observed finite scalars for displayed alternatives."""
        for scalar in self.attributes:
            if scalar.status != "observed" or scalar.value is None:
                raise ValueError("DisplayedAlternative attributes must be observed finite scalars")
        return self


class HumanJudgment(CoreContract):
    """One versioned human pairwise judgment, separate from outcome feedback.

    Attributes
    ----------
    judgment : Reference
        Stable versioned judgment identifier.
    respondent : Reference
        Respondent or synthetic-oracle identity.
    scope : Reference
        Decision scope to which this judgment applies.
    lineage : Reference
        Declared preference lineage; late updates affect only matching future
        or replayed lineages.
    scale : {'ordinal_pairwise', 'reference_point_aspiration'}
        Explicit ordinal vs reference-point meaning; pairwise votes are never
        cardinal monetary expected utility.
    left, right : DisplayedAlternative
        Distinct alternatives displayed with matching attribute schemas/units.
    outcome : {'prefer_left', 'prefer_right', 'tie', 'abstain'}
        Explicit choice, tie, or abstention (never coerced to zero).
    confidence : float or None
        Optional declared respondent confidence in ``[0, 1]``, or ``None``.
    recorded_at : Timestamp
        Instant the judgment was recorded.
    available_at : Timestamp
        Instant the judgment became causally eligible (``>= recorded_at``).
    information_snapshot : str
        SHA-256 fingerprint of the information snapshot visible to respondent.
    """

    judgment: Reference
    respondent: Reference
    scope: Reference
    lineage: Reference
    scale: PreferenceScale
    left: DisplayedAlternative
    right: DisplayedAlternative
    outcome: JudgmentOutcome
    confidence: Annotated[Binary64, Field(ge=0.0, le=1.0)] | None
    recorded_at: Timestamp
    available_at: Timestamp
    information_snapshot: Fingerprint

    @model_validator(mode="after")
    def _validate_judgment(self) -> Self:
        """Reject self-comparisons, unit mismatches and acausal availability."""
        if self.left.alternative == self.right.alternative:
            raise ValueError("HumanJudgment requires two distinct alternatives")
        if self.available_at < self.recorded_at:
            raise ValueError("HumanJudgment available_at cannot precede recorded_at")
        left_specs = tuple(s.spec for s in self.left.attributes)
        right_specs = tuple(s.spec for s in self.right.attributes)
        if left_specs != right_specs:
            raise ValueError("HumanJudgment left and right alternatives must share exact attribute schemas and units")
        return self


class PreferenceInferenceConfig(CoreContract):
    """Freeze regularized ordinal pairwise inference parameters and query budget.

    Attributes
    ----------
    reference : Reference
        Stable versioned configuration identifier.
    lineage : DefinitionLineage
        Provenance lineage for this preference model configuration.
    attributes : tuple of ObjectiveAttributeSpec
        Ordered unique attributes and optimization directions.
    regularization : float
        Positive L2 regularization ``lambda > 0`` for strict convexity.
    query_budget : int
        Hard upper bound on admitted respondent judgments.
    max_iterations : int
        Hard upper bound on Newton-Raphson iterations per update.
    tolerance : float
        Gradient infinity-norm convergence tolerance.
    """

    reference: Reference
    lineage: DefinitionLineage
    attributes: Annotated[tuple[ObjectiveAttributeSpec, ...], Field(min_length=1, max_length=MAX_ATTRIBUTES)]
    regularization: Annotated[Binary64, Field(gt=0.0, le=1e6)] = 1.0
    query_budget: Annotated[int, Field(strict=True, ge=1, le=MAX_JUDGMENTS)] = 256
    max_iterations: Annotated[int, Field(strict=True, ge=1, le=200)] = 50
    tolerance: Annotated[Binary64, Field(gt=0.0, le=1e-2)] = 1e-9

    @model_validator(mode="after")
    def _validate_attributes(self) -> Self:
        """Require unique ordered attribute dimensions."""
        ordered_references(tuple(item.spec.dimension for item in self.attributes))
        return self


class PreferenceStatePayload(CoreContract):
    """Complete serializable state for ordinal pairwise preference learning.

    Attributes
    ----------
    config : PreferenceInferenceConfig
        Fixed immutable inference configuration.
    coefficients : tuple of float
        Fitted dimensionless ordinal utility weights (never monetary utility).
    judgments : tuple of HumanJudgment
        Admitted judgments in arrival order, separate from outcome feedback.
    seen_judgment_keys : tuple of str
        Unique canonical ``judgment`` keys already admitted.
    """

    config: PreferenceInferenceConfig
    coefficients: Annotated[tuple[Binary64, ...], Field(min_length=1, max_length=MAX_ATTRIBUTES)]
    judgments: Annotated[tuple[HumanJudgment, ...], Field(max_length=MAX_JUDGMENTS)]
    seen_judgment_keys: Annotated[tuple[str, ...], Field(max_length=MAX_JUDGMENTS)]

    @model_validator(mode="after")
    def _validate_width(self) -> Self:
        """Keep fitted coefficients, query budget and seen_judgment_keys coherent."""
        if len(self.coefficients) != len(self.config.attributes):
            raise ValueError("PreferenceStatePayload coefficients width differs from configured attributes")
        if len(self.judgments) > self.config.query_budget:
            raise ValueError("PreferenceStatePayload judgments exceed configured query_budget")
        expected_keys = tuple(canonical_json([j.judgment.id, j.judgment.version]) for j in self.judgments)
        if self.seen_judgment_keys != expected_keys or len(set(expected_keys)) != len(expected_keys):
            raise ValueError("PreferenceStatePayload seen_judgment_keys must match unique admitted judgments")
        return self


class ReferencePointSpec(CoreContract):
    """Declare a multiobjective aspiration point and achievement scalarizing weights.

    Attributes
    ----------
    reference : Reference
        Stable versioned reference-point specification identifier.
    attributes : tuple of ObjectiveAttributeSpec
        Ordered unique attributes with exact units and optimization directions.
    aspirations : tuple of Scalar
        Target aspiration values in exact matching attribute units.
    weights : tuple of float
        Strictly positive achievement scalarizing weights.
    augmentation : float
        Small positive augmentation ``rho > 0`` ensuring Pareto efficiency.
    """

    reference: Reference
    attributes: Annotated[tuple[ObjectiveAttributeSpec, ...], Field(min_length=1, max_length=MAX_ATTRIBUTES)]
    aspirations: Annotated[tuple[Scalar, ...], Field(min_length=1, max_length=MAX_ATTRIBUTES)]
    weights: Annotated[tuple[Binary64, ...], Field(min_length=1, max_length=MAX_ATTRIBUTES)]
    augmentation: Annotated[Binary64, Field(gt=0.0, le=1.0)] = 1e-3

    @model_validator(mode="after")
    def _validate_spec(self) -> Self:
        """Require exact unit/schema alignment between attributes and aspirations."""
        ordered_references(tuple(item.spec.dimension for item in self.attributes))
        if len(self.aspirations) != len(self.attributes) or len(self.weights) != len(self.attributes):
            raise ValueError("ReferencePointSpec attributes, aspirations and weights must have equal length")
        if any(w <= 0.0 for w in self.weights):
            raise ValueError("ReferencePointSpec weights must be strictly positive")
        for attr, asp in zip(self.attributes, self.aspirations, strict=True):
            if asp.status != "observed" or asp.value is None:
                raise ValueError("ReferencePointSpec aspirations must be observed finite scalars")
            if asp.spec != attr.spec:
                raise ValueError("ReferencePointSpec aspiration schema/units must match attribute spec")
        return self


class ReferencePointDecision(CoreContract):
    """Result of Wierzbicki achievement-scalarizing reference-point selection.

    Attributes
    ----------
    selected : Reference or None
        Selected feasible alternative, or ``None`` if no feasible option exists.
    achievement_score : float or None
        Exact achievement scalarizing value (lower is closer to/better than
        aspiration), or ``None`` when infeasible.
    aspiration_feasible : bool
        True if at least one feasible alternative meets or dominates every
        aspiration coordinate; False signals an impossible aspiration.
    feasible_count : int
        Number of feasible alternatives evaluated.
    status : {'selected', 'impossible_aspiration_projected', 'infeasible'}
        Explicit disposition distinguishing achievable vs impossible aspirations.
    """

    selected: Reference | None
    achievement_score: Binary64 | None
    aspiration_feasible: Annotated[bool, Field(strict=True)]
    feasible_count: Annotated[int, Field(strict=True, ge=0, le=MAX_ALTERNATIVES)]
    status: Literal["selected", "impossible_aspiration_projected", "infeasible"]


class RespondentBurden(CoreImmutable):
    """Explicit respondent query burden and consistency diagnostics.

    Attributes
    ----------
    queries_used : int
        Total human judgments consumed within budget.
    query_budget : int
        Configured maximum query budget.
    decisive_count : int
        Count of ``prefer_left`` / ``prefer_right`` judgments.
    tie_count : int
        Count of explicit ``tie`` judgments.
    abstain_count : int
        Count of explicit ``abstain`` judgments.
    inconsistent_pair_count : int
        Count of unordered alternative pairs with contradictory decisive votes.
    """

    queries_used: Count
    query_budget: Annotated[int, Field(strict=True, ge=1, le=MAX_JUDGMENTS)]
    decisive_count: Count
    tie_count: Count
    abstain_count: Count
    inconsistent_pair_count: Count


class PreferenceMethodComparison(CoreImmutable):
    """Separate metrics for one evaluated preference or baseline method.

    Attributes
    ----------
    method : {'no_preference', 'direct_utility', 'inferred_pairwise', 'reference_point'}
        Evaluated decision-support method.
    selected_alternative : Reference or None
        Chosen alternative on the candidate set.
    held_out_judgment_accuracy : float or None
        Accuracy on held-out decisive pairwise judgments (never mixed with
        domain objective).
    domain_objective_value : float or None
        Separate domain objective value of the selected alternative.
    feasible : bool
        Whether the selected alternative satisfies all declared constraints.
    """

    method: PreferenceMethod
    selected_alternative: Reference | None
    held_out_judgment_accuracy: Annotated[Binary64, Field(ge=0.0, le=1.0)] | None
    domain_objective_value: Binary64 | None
    feasible: Annotated[bool, Field(strict=True)]


class PreferenceEvaluationReport(CoreContract):
    """Reproducible comparison separating prediction, burden, feasibility and objective.

    Attributes
    ----------
    evidence_disposition : {'synthetic_mechanics_only', 'prospective_human_admitted'}
        Explicit boundary preventing synthetic respondents from claiming human
        usefulness.
    cutoff : Timestamp
        Strict causal cutoff separating training judgments from late/held-out
        judgments.
    burden : RespondentBurden
        Explicit query-budget consumption and inconsistency count.
    aspiration_feasible : bool
        Whether the supplied reference-point aspiration was achievable.
    comparisons : tuple of PreferenceMethodComparison
        Separate method-by-method results for ``no_preference``,
        ``direct_utility``, ``inferred_pairwise``, and ``reference_point``.
    """

    evidence_disposition: EvidenceDisposition
    cutoff: Timestamp
    burden: RespondentBurden
    aspiration_feasible: Annotated[bool, Field(strict=True)]
    comparisons: Annotated[tuple[PreferenceMethodComparison, ...], Field(min_length=4, max_length=4)]
