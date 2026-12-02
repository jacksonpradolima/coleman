# Preference learning and multiobjective decision support

COLEMAN keeps explicit preference controls (`InitialPrior` and declared target
mixtures in `coleman.objectives.preferences` and `coleman.objectives.controls`)
separate from optional preference inference and reference-point search in
`coleman.learning.preference_support`. No-preference and direct-utility modes
remain operational in every run.

## Ordinal pairwise inference vs. cardinal utility

`PreferenceLearnerOwner` fits a dimensionless ordinal score $u_\theta(x) =
\theta^\top x$ from versioned `HumanJudgment` records by minimizing the
strictly convex L2-regularized Bradley-Terry objective over decisive votes:

$$
\mathcal{L}(\theta) = \sum_{i \in \mathcal{E}_{\text{decisive}}}
\log\Bigl(1 + \exp\bigl(-y_i\,\theta^\top (x_{i,L} - x_{i,R})\bigr)\Bigr)
+ \frac{\lambda}{2}\|\theta\|_2^2
$$

Pairwise votes produce an ordinal ranking score, never monetary expected
utility. `RespondentBurden` records ties and abstentions separately and
excludes them from binary vote updates without coercing them to zero.

## Wierzbicki reference-point search

`select_reference_point_alternative` ranks feasible multiobjective alternatives
against a declared aspiration vector $z^*$ (`ReferencePointSpec`), positive
weights $w$, and augmentation $\rho > 0$:

$$
s(x; z^*, w, \rho) = \max_{j} w_j\,d_j(x_j, z^*_j) + \rho \sum_{j} w_j\,d_j(x_j, z^*_j)
$$

Here $d_j = x_j - z^*_j$ for minimized attributes and $d_j = z^*_j - x_j$ for
maximized attributes. When no feasible alternative meets every aspiration
coordinate, the result sets `aspiration_feasible=False` and returns
`status="impossible_aspiration_projected"` so callers see the projection
directly and never receive an infeasible point.

## Causal judgment flow and state separation

Human preference state stays separate from outcome feedback. Late preference
updates (`available_at > cutoff`) and judgments from another lineage never
alter earlier decisions.

```mermaid
flowchart LR
    HJ["HumanJudgment<br/>(left, right, outcome, lineage,<br/>recorded_at, available_at)"] --> Gate["Cutoff & lineage gate<br/>(available_at <= cutoff)"]
    Gate --> Burden["RespondentBurden<br/>(queries, ties, abstains, contradictions)"]
    Gate --> Fit["PreferenceLearnerOwner<br/>(ordinal weights only; no outcome feedback)"]
    RP["ReferencePointSpec<br/>(aspirations, directions, units)"] --> Search["Wierzbicki scalarizer<br/>(achievable vs impossible aspiration)"]
    Fit --> Report["PreferenceEvaluationReport<br/>(4 separate metrics)"]
    Search --> Report
```

## Separate reporting and evidence limits

`evaluate_preference_protocol` reports four quantities separately so callers
can inspect tradeoffs without collapsing them into one score:

1. Held-out decisive judgment accuracy (`held_out_judgment_accuracy`) scored on
   each judgment's actual displayed alternatives.
2. Respondent query burden (`queries_used`, `query_budget`, ties, abstentions,
   and contradictory pairs).
3. Constraint feasibility (`feasible`, `aspiration_feasible`).
4. Separate domain objective (`domain_objective_value`) across `no_preference`,
   `direct_utility`, `inferred_pairwise`, and `reference_point`.

Synthetic respondents test solver mechanics only (`evidence_disposition =
"synthetic_mechanics_only"`). Claims of human usefulness require prospective
public admissible human studies.
